#include "phone.hpp"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "esp_event.h"
#include "esp_heap_caps.h"
#include "esp_http_server.h"
#include "esp_log.h"
#include "esp_timer.h"
#include "jpeg_decoder.h"
#include "esp_netif.h"
#include "esp_wifi.h"
#include "freertos/FreeRTOS.h"
#include "freertos/semphr.h"
#include "nvs_flash.h"

#include "full_page.hpp"

namespace pcb::phone {
namespace {

const char *TAG = "phone";

SemaphoreHandle_t g_lock = nullptr;   // guards g_job / g_pending
SemaphoreHandle_t g_done = nullptr;   // given by finish()
Job g_job;
bool g_pending = false;
bool g_taken = false;
char g_reply[1536];
const char *g_full_json = nullptr;   // full-board build only
constexpr int kMaxFullTemplates = 4;
const uint8_t *g_full_tpl[kMaxFullTemplates] = {};   // packed stored boards (flash)
size_t g_full_tpl_bytes[kMaxFullTemplates] = {};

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
pre{white-space:pre-wrap;font-size:13px;background:#f2f2f2;padding:10px;border-radius:8px;border-left:6px solid #999}
pre.good{border-color:#1d8a3a;background:#eef8f0}
pre.bad{border-color:#c0392b;background:#fbeeee}
#st{font-size:15px;margin:8px 0}
</style></head><body>
<h1>PCB defect check &mdash; phone camera</h1>
<div id="fl" style="display:none;font-size:18px;margin:4px 0 10px"><a href="/demo">Demo: whole board 06 &rarr;</a> &middot; <a href="/full">Full board comparison &rarr;</a></div>
<label>Board under the phone</label>
<select id="board"></select>
<button id="bt" class="b">1. Photo of the TEMPLATE sheet</button>
<button id="bc">2. Photo of the TEST sheet</button>
<label><input type="checkbox" id="skip"> skip the template (use the stored one)</label>
<input type="file" id="file" accept="image/*" capture="environment" style="display:none">
<div id="st">Hold the phone flat over ONE sheet, centred, all 4 corner squares in view. Cover or fold away the other sheet on the page if you can.</div>
<pre id="out"></pre>
<script>
fetch('/fullboard.json').then(r=>{if(r.ok)document.getElementById('fl').style.display='block';}).catch(()=>{});
const sel=document.getElementById('board');
for(let i=0;i<10;i++){const o=document.createElement('option');o.value=i;o.text='Board '+i+(i>=8?' (clean: same sheet twice)':'');sel.appendChild(o);}
let action='t';const file=document.getElementById('file'),st=document.getElementById('st'),out=document.getElementById('out');
document.getElementById('bt').onclick=()=>{action='t';file.value='';file.click();};
document.getElementById('bc').onclick=()=>{action='c';file.value='';file.click();};
file.onchange=async()=>{
  const f=file.files[0];if(!f)return;
  const btns=document.querySelectorAll('button');btns.forEach(b=>b.disabled=true);
  const what=(action==='t'?'TEMPLATE':'TEST')+' of board '+sel.value;
  out.textContent='';out.className='';
  try{
    st.textContent=what+': scaling the photo...';
    const bmp=await createImageBitmap(f);
    const k=Math.min(1,1600/Math.max(bmp.width,bmp.height));
    let w=Math.round(bmp.width*k)&~1,h=Math.round(bmp.height*k)&~1;
    if(w>h&&h>1200){const k2=1200/h;w=Math.round(w*k2)&~1;h=1200;}
    const c=document.createElement('canvas');c.width=w;c.height=h;
    const ctx=c.getContext('2d');ctx.drawImage(bmp,0,0,w,h);
    const buf=await new Promise(res=>c.toBlob(res,'image/jpeg',0.88));
    st.textContent=what+': sending '+(buf.size/1e3).toFixed(0)+' KB, then the chip runs every model (about 20 s)...';
    const a=(action==='c'&&document.getElementById('skip').checked)?'s':action;
    const r=await fetch('/upload?board='+sel.value+'&action='+a,{method:'POST',body:buf,headers:{'Content-Type':'image/jpeg'}});
    const txt=await r.text();
    const bad=!r.ok||/FAILED|stalled|not a JPEG|busy/.test(txt);
    const tm=new Date().toLocaleTimeString();
    out.className=bad?'bad':'good';
    out.textContent=(bad?'FAILED':'OK')+': '+what+' ('+tm+')\n\n'+txt;
    st.textContent=bad?'Retake this photo.':(action==='t'?'Template stored. Now put the TEST sheet down and press 2.':'Test done. Pick the next board.');
  }catch(e){out.className='bad';out.textContent='FAILED: '+what+'\n'+e;st.textContent='Retake this photo.';}
  btns.forEach(b=>b.disabled=false);
};
</script></body></html>)HTML";

esp_err_t page_get(httpd_req_t *req)
{
    httpd_resp_set_type(req, "text/html");
    return httpd_resp_send(req, kPage, sizeof(kPage) - 1);
}

esp_err_t full_page_get(httpd_req_t *req)
{
    if (g_full_json == nullptr) {
        httpd_resp_send_err(req, HTTPD_404_NOT_FOUND, "not a full-board build");
        return ESP_OK;
    }
    httpd_resp_set_type(req, "text/html");
    return httpd_resp_send(req, kFullPage, sizeof(kFullPage) - 1);
}

esp_err_t demo_page_get(httpd_req_t *req)
{
    if (g_full_json == nullptr) {
        httpd_resp_send_err(req, HTTPD_404_NOT_FOUND, "not a full-board build");
        return ESP_OK;
    }
    httpd_resp_set_type(req, "text/html");
    return httpd_resp_send(req, kDemoPage, sizeof(kDemoPage) - 1);
}

esp_err_t full_js_get(httpd_req_t *req)
{
    httpd_resp_set_type(req, "application/javascript");
    return httpd_resp_send(req, kFullCommonJs, sizeof(kFullCommonJs) - 1);
}

esp_err_t full_json_get(httpd_req_t *req)
{
    if (g_full_json == nullptr) {
        httpd_resp_send_err(req, HTTPD_404_NOT_FOUND, "not a full-board build");
        return ESP_OK;
    }
    httpd_resp_set_type(req, "application/json");
    return httpd_resp_sendstr(req, g_full_json);
}

int query_int(const char *query, const char *key, int fallback);

// The stored template of full board ?b=N, packed rows (1 = no copper): the
// page lines each region of the photos up against it before sending.
esp_err_t full_tpl_get(httpd_req_t *req)
{
    char query[32] = {};
    httpd_req_get_url_query_str(req, query, sizeof(query));
    const int b = query_int(query, "b", -1);
    if (b < 0 || b >= kMaxFullTemplates || g_full_tpl[b] == nullptr) {
        httpd_resp_send_err(req, HTTPD_404_NOT_FOUND, "no such board");
        return ESP_OK;
    }
    httpd_resp_set_type(req, "application/octet-stream");
    httpd_resp_set_hdr(req, "Cache-Control", "max-age=3600");
    constexpr size_t kChunk = 16 * 1024;
    for (size_t at = 0; at < g_full_tpl_bytes[b]; at += kChunk) {
        const size_t n = g_full_tpl_bytes[b] - at < kChunk ? g_full_tpl_bytes[b] - at : kChunk;
        if (httpd_resp_send_chunk(req, reinterpret_cast<const char *>(g_full_tpl[b] + at),
                                  static_cast<ssize_t>(n)) != ESP_OK) {
            httpd_resp_send_chunk(req, nullptr, 0);
            return ESP_FAIL;
        }
    }
    return httpd_resp_send_chunk(req, nullptr, 0);
}

esp_err_t icon_get(httpd_req_t *req)
{
    httpd_resp_set_status(req, "204 No Content");
    return httpd_resp_send(req, nullptr, 0);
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
    char query[128] = {};
    httpd_req_get_url_query_str(req, query, sizeof(query));
    const int board = query_int(query, "board", 0);
    char action[4] = "c";
    httpd_query_key_value(query, "action", action, sizeof(action));
    const size_t n = req->content_len;   // a JPEG (the page re-encodes the photo)
    if (n < 1000 || n > kMaxJpegBytes) {
        return reply_text(req, "400 Bad Request", "expected a JPEG under 3 MB");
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
    const int64_t t0 = esp_timer_get_time();
    size_t got = 0;
    int timeouts = 0;
    while (got < n) {
        const size_t want = n - got < 8192 ? n - got : 8192;
        const int r = httpd_req_recv(req, reinterpret_cast<char *>(buf) + got, want);
        if (r == HTTPD_SOCK_ERR_TIMEOUT) {
            if (++timeouts >= 4) {
                ESP_LOGE(TAG, "upload stalled at %u of %u bytes", static_cast<unsigned>(got),
                         static_cast<unsigned>(n));
                heap_caps_free(buf);
                return reply_text(req, "408 Request Timeout", "the upload stalled; try again");
            }
            continue;
        }
        if (r <= 0) {
            ESP_LOGE(TAG, "upload broke off at %u of %u bytes", static_cast<unsigned>(got),
                     static_cast<unsigned>(n));
            heap_caps_free(buf);
            return ESP_FAIL;
        }
        timeouts = 0;
        got += static_cast<size_t>(r);
    }
    const double recv_ms = (esp_timer_get_time() - t0) / 1000.0;

    // Decode to RGB565, high byte first (as the OV3660 delivers it).
    esp_jpeg_image_cfg_t cfg = {};
    cfg.indata = buf;
    cfg.indata_size = n;
    cfg.out_format = JPEG_IMAGE_FORMAT_RGB565;
    cfg.out_scale = JPEG_IMAGE_SCALE_0;
    cfg.flags.swap_color_bytes = 1;
    esp_jpeg_image_output_t info = {};
    if (esp_jpeg_get_image_info(&cfg, &info) != ESP_OK || info.width < 64 || info.height < 64 ||
        info.width > kMaxW || info.height > kMaxH) {
        heap_caps_free(buf);
        return reply_text(req, "400 Bad Request", "not a JPEG the chip can read (max 1600 px)");
    }
    const int w = info.width & ~1;
    const int h = info.height;
    const size_t rgb_bytes = static_cast<size_t>(info.width) * info.height * 2;
    auto *rgb = static_cast<uint8_t *>(heap_caps_malloc(rgb_bytes, MALLOC_CAP_SPIRAM));
    if (rgb == nullptr) {
        heap_caps_free(buf);
        return reply_text(req, "500 Internal Server Error", "not enough PSRAM for this photo");
    }
    cfg.outbuf = rgb;
    cfg.outbuf_size = rgb_bytes;
    const int64_t t1 = esp_timer_get_time();
    const esp_err_t derr = esp_jpeg_decode(&cfg, &info);
    if (derr != ESP_OK) {
        heap_caps_free(buf);
        heap_caps_free(rgb);
        return reply_text(req, "400 Bad Request", "JPEG decode failed");
    }
    if (w != static_cast<int>(info.width)) {   // odd width: repack rows to an even width
        for (int y = 1; y < h; ++y) {
            memmove(rgb + static_cast<size_t>(y) * w * 2, rgb + static_cast<size_t>(y) * info.width * 2,
                    static_cast<size_t>(w) * 2);
        }
    }
    ESP_LOGI(TAG, "photo for board %d (%c): %u KB JPEG received in %.0f ms, %dx%d decoded in %.0f ms",
             board, action[0], static_cast<unsigned>(n / 1024), recv_ms, w, h,
             (esp_timer_get_time() - t1) / 1000.0);

    xSemaphoreTake(g_done, 0);   // clear a stale signal
    xSemaphoreTake(g_lock, portMAX_DELAY);
    g_job = Job{};
    g_job.rgb565 = rgb;
    g_job.w = w;
    g_job.h = h;
    g_job.board = board;
    g_job.action = action[0];
    g_job.jpeg = buf;              // the JPEG goes to the PC log too
    g_job.jpeg_len = n;
    if (action[0] == 'f') {
        g_job.full_board = query_int(query, "fb", -1);
        g_job.full_test = query_int(query, "ft", -1);
        g_job.full_region = query_int(query, "fr", -1);
        g_job.custom_t_red = query_int(query, "tr", -1);
        g_job.custom_t_green = query_int(query, "tg", -1);
        g_job.custom_x0 = query_int(query, "x0", 0);
        g_job.custom_y0 = query_int(query, "y0", 0);
    }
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
    hc.stack_size = 8192;
    hc.max_uri_handlers = 13;
    hc.recv_wait_timeout = 15;
    hc.send_wait_timeout = 15;
    if (httpd_start(&server, &hc) != ESP_OK) {
        ESP_LOGE(TAG, "httpd_start failed");
        return false;
    }
    static const httpd_uri_t page = {"/", HTTP_GET, page_get, nullptr};
    static const httpd_uri_t icon = {"/favicon.ico", HTTP_GET, icon_get, nullptr};
    static const httpd_uri_t upload = {"/upload", HTTP_POST, upload_post, nullptr};
    static const httpd_uri_t full = {"/full", HTTP_GET, full_page_get, nullptr};
    static const httpd_uri_t full_json = {"/fullboard.json", HTTP_GET, full_json_get, nullptr};
    static const httpd_uri_t full_js = {"/fullcommon.js", HTTP_GET, full_js_get, nullptr};
    static const httpd_uri_t demo = {"/demo", HTTP_GET, demo_page_get, nullptr};
    static const httpd_uri_t full_tpl = {"/fulltpl.bin", HTTP_GET, full_tpl_get, nullptr};
    httpd_register_uri_handler(server, &page);
    httpd_register_uri_handler(server, &full);
    httpd_register_uri_handler(server, &full_json);
    httpd_register_uri_handler(server, &full_js);
    httpd_register_uri_handler(server, &demo);
    httpd_register_uri_handler(server, &full_tpl);
    httpd_register_uri_handler(server, &upload);
    httpd_register_uri_handler(server, &icon);
    ESP_LOGI(TAG, "phone camera: join Wi-Fi \"%s\" (password %s), open http://192.168.4.1",
             kSsid, kPassword);
    return true;
}

void set_full_json(const char *json)
{
    g_full_json = json;
}

void set_full_template(int board, const uint8_t *packed, size_t bytes)
{
    if (board >= 0 && board < kMaxFullTemplates) {
        g_full_tpl[board] = packed;
        g_full_tpl_bytes[board] = bytes;
    }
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
    if (g_job.jpeg != nullptr) {
        heap_caps_free(g_job.jpeg);
        g_job.jpeg = nullptr;
    }
    g_taken = false;
    xSemaphoreGive(g_lock);
    xSemaphoreGive(g_done);
}

}  // namespace pcb::phone
