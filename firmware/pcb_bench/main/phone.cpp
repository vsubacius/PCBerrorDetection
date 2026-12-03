#include "phone.hpp"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "esp_event.h"
#include "esp_heap_caps.h"
#include "esp_http_server.h"
#include "esp_log.h"
#include "esp_netif.h"
#include "esp_wifi.h"
#include "freertos/FreeRTOS.h"
#include "freertos/semphr.h"
#include "nvs_flash.h"

namespace pcb::phone {
namespace {

const char *TAG = "phone";

SemaphoreHandle_t g_lock = nullptr;   // guards g_job / g_pending
SemaphoreHandle_t g_done = nullptr;   // given by finish()
Job g_job;
bool g_pending = false;
bool g_taken = false;
char g_reply[1536];

// The page: pick the board, photograph the TEMPLATE sheet, then the TEST sheet.
const char kPage[] = R"HTML(<!DOCTYPE html>
<html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>PCB S3 camera</title>
<style>
body{font-family:-apple-system,system-ui,sans-serif;margin:16px;max-width:520px}
h1{font-size:20px;margin:0 0 12px}
select,button{font-size:18px;padding:12px;width:100%;margin:6px 0;border-radius:10px}
button{background:#1d6b3a;color:#fff;border:0}
button.b{background:#2b4f8a}
button:disabled{opacity:.5}
pre{white-space:pre-wrap;font-size:13px;background:#f2f2f2;padding:10px;border-radius:8px}
#st{font-size:15px;margin:8px 0}
</style></head><body>
<h1>PCB defect check &mdash; phone camera</h1>
<label>Board under the phone</label>
<select id="board"></select>
<button id="bt" class="b">1. Photo of the TEMPLATE sheet</button>
<button id="bc">2. Photo of the TEST sheet</button>
<label><input type="checkbox" id="skip"> skip the template (use the stored one)</label>
<input type="file" id="file" accept="image/*" capture="environment" style="display:none">
<div id="st">Hold the phone flat over the sheet, all 4 corner squares in view.</div>
<pre id="out"></pre>
<script>
const sel=document.getElementById('board');
for(let i=0;i<10;i++){const o=document.createElement('option');o.value=i;o.text='Board '+i+(i>=8?' (clean: same sheet twice)':'');sel.appendChild(o);}
let action='t';const file=document.getElementById('file'),st=document.getElementById('st'),out=document.getElementById('out');
document.getElementById('bt').onclick=()=>{action='t';file.value='';file.click();};
document.getElementById('bc').onclick=()=>{action='c';file.value='';file.click();};
file.onchange=async()=>{
  const f=file.files[0];if(!f)return;
  const btns=document.querySelectorAll('button');btns.forEach(b=>b.disabled=true);
  try{
    st.textContent='Scaling the photo...';
    const bmp=await createImageBitmap(f);
    const k=Math.min(1,1600/Math.max(bmp.width,bmp.height));
    let w=Math.round(bmp.width*k)&~1,h=Math.round(bmp.height*k)&~1;
    if(w>h&&h>1200){const k2=1200/h;w=Math.round(w*k2)&~1;h=1200;}
    const c=document.createElement('canvas');c.width=w;c.height=h;
    const ctx=c.getContext('2d');ctx.drawImage(bmp,0,0,w,h);
    const px=ctx.getImageData(0,0,w,h).data;const buf=new Uint8Array(w*h*2);
    for(let i=0,j=0;i<px.length;i+=4,j+=2){const v=((px[i]>>3)<<11)|((px[i+1]>>2)<<5)|(px[i+2]>>3);buf[j]=v>>8;buf[j+1]=v&255;}
    st.textContent='Sending '+w+'x'+h+' ('+(buf.length/1e6).toFixed(1)+' MB) and running the models...';
    const a=(action==='c'&&document.getElementById('skip').checked)?'s':action;
    const r=await fetch('/upload?board='+sel.value+'&action='+a+'&w='+w+'&h='+h,{method:'POST',body:buf});
    out.textContent=await r.text();
    st.textContent=action==='t'?'Template done. Now put the TEST sheet down and press 2.':'Done. Pick the next board.';
  }catch(e){st.textContent='Failed: '+e;}
  btns.forEach(b=>b.disabled=false);
};
</script></body></html>)HTML";

esp_err_t page_get(httpd_req_t *req)
{
    httpd_resp_set_type(req, "text/html");
    return httpd_resp_send(req, kPage, sizeof(kPage) - 1);
}

int query_int(const char *query, const char *key, int fallback)
{
    char v[16];
    if (httpd_query_key_value(query, key, v, sizeof(v)) == ESP_OK) {
        return atoi(v);
    }
    return fallback;
}

esp_err_t reply_text(httpd_req_t *req, const char *status, const char *text)
{
    httpd_resp_set_status(req, status);
    httpd_resp_set_type(req, "text/plain");
    return httpd_resp_sendstr(req, text);
}

esp_err_t upload_post(httpd_req_t *req)
{
    char query[96] = {};
    httpd_req_get_url_query_str(req, query, sizeof(query));
    const int w = query_int(query, "w", 0);
    const int h = query_int(query, "h", 0);
    const int board = query_int(query, "board", 0);
    char action[4] = "c";
    httpd_query_key_value(query, "action", action, sizeof(action));
    const size_t n = static_cast<size_t>(w) * h * 2;
    if (w < 64 || h < 64 || w > kMaxW || h > kMaxH || req->content_len != n) {
        return reply_text(req, "400 Bad Request", "bad image size");
    }

    xSemaphoreTake(g_lock, portMAX_DELAY);
    const bool busy = g_pending || g_taken;
    xSemaphoreGive(g_lock);
    if (busy) {
        return reply_text(req, "503 Service Unavailable", "busy with the previous photo; try again");
    }

    auto *buf = static_cast<uint8_t *>(heap_caps_malloc(n, MALLOC_CAP_SPIRAM));
    if (buf == nullptr) {
        return reply_text(req, "500 Internal Server Error", "not enough PSRAM for this photo");
    }
    size_t got = 0;
    while (got < n) {
        const int r = httpd_req_recv(req, reinterpret_cast<char *>(buf) + got, n - got);
        if (r == HTTPD_SOCK_ERR_TIMEOUT) {
            continue;
        }
        if (r <= 0) {
            heap_caps_free(buf);
            return ESP_FAIL;
        }
        got += static_cast<size_t>(r);
    }
    ESP_LOGI(TAG, "photo %dx%d for board %d (%c) received", w, h, board, action[0]);

    xSemaphoreTake(g_done, 0);   // clear a stale signal
    xSemaphoreTake(g_lock, portMAX_DELAY);
    g_job = {buf, w, h, board, action[0]};
    g_pending = true;
    xSemaphoreGive(g_lock);

    // The main loop runs the pipeline and calls finish().
    if (xSemaphoreTake(g_done, pdMS_TO_TICKS(120000)) != pdTRUE) {
        return reply_text(req, "504 Gateway Timeout", "the chip did not finish in 2 minutes");
    }
    return reply_text(req, "200 OK", g_reply);
}

}  // namespace

bool start()
{
    g_lock = xSemaphoreCreateMutex();
    g_done = xSemaphoreCreateBinary();

    esp_err_t err = nvs_flash_init();
    if (err == ESP_ERR_NVS_NO_FREE_PAGES || err == ESP_ERR_NVS_NEW_VERSION_FOUND) {
        nvs_flash_erase();
        err = nvs_flash_init();
    }
    if (err != ESP_OK || esp_netif_init() != ESP_OK) {
        ESP_LOGE(TAG, "nvs / netif init failed");
        return false;
    }
    esp_event_loop_create_default();
    esp_netif_create_default_wifi_ap();
    wifi_init_config_t cfg = WIFI_INIT_CONFIG_DEFAULT();
    if (esp_wifi_init(&cfg) != ESP_OK) {
        ESP_LOGE(TAG, "esp_wifi_init failed");
        return false;
    }
    wifi_config_t ap = {};
    strncpy(reinterpret_cast<char *>(ap.ap.ssid), kSsid, sizeof(ap.ap.ssid));
    ap.ap.ssid_len = static_cast<uint8_t>(strlen(kSsid));
    strncpy(reinterpret_cast<char *>(ap.ap.password), kPassword, sizeof(ap.ap.password));
    ap.ap.channel = 6;
    ap.ap.max_connection = 2;
    ap.ap.authmode = WIFI_AUTH_WPA2_PSK;
    esp_wifi_set_mode(WIFI_MODE_AP);
    esp_wifi_set_config(WIFI_IF_AP, &ap);
    if (esp_wifi_start() != ESP_OK) {
        ESP_LOGE(TAG, "esp_wifi_start failed");
        return false;
    }

    httpd_handle_t server = nullptr;
    httpd_config_t hc = HTTPD_DEFAULT_CONFIG();
    hc.stack_size = 6144;
    hc.recv_wait_timeout = 15;
    hc.send_wait_timeout = 15;
    if (httpd_start(&server, &hc) != ESP_OK) {
        ESP_LOGE(TAG, "httpd_start failed");
        return false;
    }
    static const httpd_uri_t page = {"/", HTTP_GET, page_get, nullptr};
    static const httpd_uri_t upload = {"/upload", HTTP_POST, upload_post, nullptr};
    httpd_register_uri_handler(server, &page);
    httpd_register_uri_handler(server, &upload);
    ESP_LOGI(TAG, "phone camera: join Wi-Fi \"%s\" (password %s), open http://192.168.4.1",
             kSsid, kPassword);
    return true;
}

bool take(Job *job)
{
    if (g_lock == nullptr) {
        return false;
    }
    xSemaphoreTake(g_lock, portMAX_DELAY);
    const bool have = g_pending;
    if (have) {
        *job = g_job;
        g_pending = false;
        g_taken = true;
    }
    xSemaphoreGive(g_lock);
    return have;
}

void finish(const char *reply)
{
    xSemaphoreTake(g_lock, portMAX_DELAY);
    snprintf(g_reply, sizeof(g_reply), "%s", reply);
    if (g_job.rgb565 != nullptr) {
        heap_caps_free(g_job.rgb565);
        g_job.rgb565 = nullptr;
    }
    g_taken = false;
    xSemaphoreGive(g_lock);
    xSemaphoreGive(g_done);
}

}  // namespace pcb::phone
