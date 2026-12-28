package com.trendscan.stock;

import android.app.Activity;
import android.content.Intent;
import android.content.SharedPreferences;
import android.app.Notification;
import android.app.NotificationChannel;
import android.app.NotificationManager;
import android.app.PendingIntent;
import android.os.Build;
import android.os.VibrationEffect;
import android.os.Vibrator;
import android.graphics.Color;
import android.net.Uri;
import android.os.Bundle;
import android.webkit.JavascriptInterface;
import android.webkit.WebResourceRequest;
import android.webkit.WebResourceResponse;
import android.webkit.WebSettings;
import android.webkit.WebView;
import android.webkit.WebViewClient;

import androidx.webkit.WebViewAssetLoader;

import org.json.JSONObject;

import java.io.ByteArrayOutputStream;
import java.io.File;
import java.io.FileInputStream;
import java.io.FileOutputStream;
import java.io.InputStream;
import java.io.OutputStream;
import java.net.HttpURLConnection;
import java.net.URL;
import java.nio.charset.StandardCharsets;
import java.util.Iterator;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;

/**
 * 화면은 assets/www/index.html (WebView)로 그리고,
 * 시세 요청은 이 네이티브 코드가 대신 보냅니다. (앱이라 브라우저 CORS 제한이 없음)
 */
public class MainActivity extends Activity {

    private static final String APP_HOST = "appassets.androidplatform.net";
    // 이 주소로 시작하는 요청만 허용 (한국투자증권 실전/모의 서버 + 스캔 결과)
    private static final String[] ALLOWED = {
            "https://openapi.koreainvestment.com:9443/",
            "https://openapivts.koreainvestment.com:29443/",
            "https://raw.githubusercontent.com/sjh8522/stock-app/main/docs/"   // 전 종목 스캔 결과
    };

    private WebView web;
    // 앱 안 업데이트: 화면(index.html)만 바뀐 업데이트는 내려받아 files/ota/index.html 로 대신 띄움
    private File otaFile;
    private SharedPreferences otaPrefs;
    private int builtVersion = 0;
    private boolean useOta = false;
    private final ExecutorService pool = Executors.newFixedThreadPool(4);

    @Override
    protected void onCreate(Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);
        getWindow().setStatusBarColor(Color.parseColor("#0f1115"));
        getWindow().setNavigationBarColor(Color.parseColor("#0f1115"));

        // 매수·매도 알림 채널 + (안드로이드 13 이상) 알림 권한 요청
        if (Build.VERSION.SDK_INT >= 26) {
            NotificationManager nm = (NotificationManager) getSystemService(NOTIFICATION_SERVICE);
            nm.deleteNotificationChannel("signal");   // 예전 기본 소리 채널 정리 (채널 소리는 만든 뒤 못 바꿈)
            NotificationChannel ch = new NotificationChannel("signal2", "매수·매도 알림 (띵동)", NotificationManager.IMPORTANCE_HIGH);
            ch.enableVibration(true); ch.setVibrationPattern(new long[]{0, 300, 150, 300});
            ch.setSound(android.net.Uri.parse("android.resource://" + getPackageName() + "/" + R.raw.dingdong),
                new android.media.AudioAttributes.Builder().setUsage(android.media.AudioAttributes.USAGE_NOTIFICATION)
                    .setContentType(android.media.AudioAttributes.CONTENT_TYPE_SONIFICATION).build());
            nm.createNotificationChannel(ch);
        }
        if (Build.VERSION.SDK_INT >= 33 && checkSelfPermission("android.permission.POST_NOTIFICATIONS") != android.content.pm.PackageManager.PERMISSION_GRANTED) {
            requestPermissions(new String[]{"android.permission.POST_NOTIFICATIONS"}, 7);
        }

        otaFile = new File(new File(getFilesDir(), "ota"), "index.html");
        otaPrefs = getSharedPreferences("ota", MODE_PRIVATE);
        try { builtVersion = getPackageManager().getPackageInfo(getPackageName(), 0).versionCode; } catch (Exception ignored) { }
        int otaV = otaPrefs.getInt("v", 0);
        if (otaV > builtVersion && otaFile.exists()) {
            // 지난번에 새 화면이 정상 시작 확인을 못 받았으면(실패) 버리고 기본 화면으로
            if (!otaPrefs.getBoolean("ok", false) && otaPrefs.getInt("tries", 0) >= 1) {
                otaFile.delete(); otaPrefs.edit().putInt("bad", otaV).putInt("v", 0).apply();
            } else {
                useOta = true;
                otaPrefs.edit().putInt("tries", otaPrefs.getInt("tries", 0) + 1).apply();
            }
        }

        final WebViewAssetLoader loader = new WebViewAssetLoader.Builder()
                .addPathHandler("/assets/", new WebViewAssetLoader.AssetsPathHandler(this))
                .build();

        web = new WebView(this);
        web.setBackgroundColor(Color.parseColor("#0f1115"));
        WebSettings s = web.getSettings();
        s.setMediaPlaybackRequiresUserGesture(false);
        s.setJavaScriptEnabled(true);
        s.setDomStorageEnabled(true);
        s.setAllowFileAccess(false);
        s.setAllowContentAccess(false);

        web.setWebViewClient(new WebViewClient() {
            @Override
            public WebResourceResponse shouldInterceptRequest(WebView view, WebResourceRequest request) {
                Uri u = request.getUrl();
                if (useOta && APP_HOST.equals(u.getHost()) && "/assets/www/index.html".equals(u.getPath())) {
                    try { return new WebResourceResponse("text/html", "UTF-8", new FileInputStream(otaFile)); } catch (Exception ignored) { }
                }
                return loader.shouldInterceptRequest(u);
            }

            @Override
            public boolean shouldOverrideUrlLoading(WebView view, WebResourceRequest request) {
                Uri u = request.getUrl();
                if (APP_HOST.equals(u.getHost())) return false;
                try {
                    startActivity(new Intent(Intent.ACTION_VIEW, u)); // 외부 링크는 브라우저로
                } catch (Exception ignored) { }
                return true;
            }
        });

        web.addJavascriptInterface(new Bridge(), "Native");
        web.loadUrl("https://" + APP_HOST + "/assets/www/index.html");
        setContentView(web);
    }

    @Override
    public void onBackPressed() {
        web.evaluateJavascript("window.onBack ? String(window.onBack()) : 'false'", value -> {
            if (!"\"true\"".equals(value) && !"true".equals(value)) {
                MainActivity.super.onBackPressed();
            }
        });
    }

    @Override
    protected void onPause() {
        super.onPause();
        web.evaluateJavascript("window.onAppPause && window.onAppPause()", null);
    }

    @Override
    protected void onResume() {
        super.onResume();
        if (web != null) web.evaluateJavascript("window.onAppResume && window.onAppResume()", null);
    }

    @Override
    protected void onDestroy() {
        pool.shutdownNow();
        if (web != null) web.destroy();
        super.onDestroy();
    }

    private class Bridge {
        /** 매수·매도 알림 (휴대폰 알림창 + 진동). 같은 id 는 덮어씀 */
        @JavascriptInterface
        public boolean pushAlert(String title, String body, int id) {
            try {
                Intent it = new Intent(MainActivity.this, MainActivity.class).addFlags(Intent.FLAG_ACTIVITY_SINGLE_TOP);
                PendingIntent pi = PendingIntent.getActivity(MainActivity.this, 0, it, PendingIntent.FLAG_IMMUTABLE | PendingIntent.FLAG_UPDATE_CURRENT);
                Notification.Builder b = Build.VERSION.SDK_INT >= 26 ? new Notification.Builder(MainActivity.this, "signal2") : new Notification.Builder(MainActivity.this);
                b.setSmallIcon(android.R.drawable.stat_notify_more).setContentTitle(title).setContentText(body)
                 .setStyle(new Notification.BigTextStyle().bigText(body)).setAutoCancel(true).setContentIntent(pi);
                if (Build.VERSION.SDK_INT < 26) b.setDefaults(Notification.DEFAULT_VIBRATE | Notification.DEFAULT_LIGHTS).setSound(android.net.Uri.parse("android.resource://" + getPackageName() + "/" + R.raw.dingdong)).setPriority(Notification.PRIORITY_HIGH);
                ((NotificationManager) getSystemService(NOTIFICATION_SERVICE)).notify(id, b.build());
                return true;
            } catch (Exception e) { return false; }
        }

        /** 진동만 */
        @JavascriptInterface
        public void vibrate(int ms) {
            try {
                Vibrator v = (Vibrator) getSystemService(VIBRATOR_SERVICE);
                if (v == null) return;
                if (Build.VERSION.SDK_INT >= 26) v.vibrate(VibrationEffect.createOneShot(ms, VibrationEffect.DEFAULT_AMPLITUDE)); else v.vibrate(ms);
            } catch (Exception ignored) { }
        }

        /** 지금 떠 있는 화면 버전 (내려받은 업데이트 또는 설치된 앱) */
        @JavascriptInterface
        public int otaVersion() { return useOta ? otaPrefs.getInt("v", builtVersion) : builtVersion; }

        @JavascriptInterface
        public int appVersion() { return builtVersion; }

        @JavascriptInterface
        public int otaBad() { return otaPrefs.getInt("bad", 0); }

        /** 새 화면이 정상 시작됨 → 계속 사용 */
        @JavascriptInterface
        public void otaGood() { if (useOta) otaPrefs.edit().putBoolean("ok", true).putInt("tries", 0).apply(); }

        /** 내려받은 새 화면 저장 (다음 시작부터 적용) */
        @JavascriptInterface
        public boolean otaSave(String html, int v) {
            try {
                if (v <= builtVersion || html == null || !html.contains("</html>")) return false;
                File dir = otaFile.getParentFile(); if (dir != null) dir.mkdirs();
                File tmp = new File(dir, "index.tmp");
                try (FileOutputStream fo = new FileOutputStream(tmp)) { fo.write(html.getBytes(StandardCharsets.UTF_8)); }
                if (!tmp.renameTo(otaFile)) { otaFile.delete(); if (!tmp.renameTo(otaFile)) return false; }
                otaPrefs.edit().putInt("v", v).putBoolean("ok", false).putInt("tries", 0).apply();
                return true;
            } catch (Exception e) { return false; }
        }

        /** 저장한 새 화면으로 다시 시작 */
        @JavascriptInterface
        public void reloadApp() { runOnUiThread(() -> recreate()); }

        @JavascriptInterface
        public void request(final String id, final String method, final String url,
                            final String headersJson, final String body) {
            pool.execute(() -> {
                int status = 0;
                String text;
                HttpURLConnection con = null;
                try {
                    boolean ok = false;
                    for (String a : ALLOWED) if (url.startsWith(a)) ok = true;
                    if (!ok) throw new SecurityException("허용되지 않은 주소: " + url);

                    con = (HttpURLConnection) new URL(url).openConnection();
                    con.setRequestMethod(method);
                    con.setConnectTimeout(8000);
                    con.setReadTimeout(10000);
                    if (headersJson != null && !headersJson.isEmpty()) {
                        JSONObject h = new JSONObject(headersJson);
                        Iterator<String> keys = h.keys();
                        while (keys.hasNext()) {
                            String k = keys.next();
                            con.setRequestProperty(k, h.getString(k));
                        }
                    }
                    if (body != null && !body.isEmpty()) {
                        con.setDoOutput(true);
                        try (OutputStream os = con.getOutputStream()) {
                            os.write(body.getBytes(StandardCharsets.UTF_8));
                        }
                    }
                    status = con.getResponseCode();
                    InputStream is = status >= 400 ? con.getErrorStream() : con.getInputStream();
                    text = readAll(is);
                } catch (Exception e) {
                    text = e.getClass().getSimpleName() + ": " + e.getMessage();
                } finally {
                    if (con != null) con.disconnect();
                }
                final String js = "window.__nativeCb(" + JSONObject.quote(id) + "," + status + ","
                        + JSONObject.quote(text == null ? "" : text) + ")";
                web.post(() -> web.evaluateJavascript(js, null));
            });
        }
    }

    private static String readAll(InputStream is) throws Exception {
        if (is == null) return "";
        ByteArrayOutputStream out = new ByteArrayOutputStream();
        byte[] buf = new byte[8192];
        int n;
        while ((n = is.read(buf)) > 0) out.write(buf, 0, n);
        is.close();
        return out.toString("UTF-8");
    }
}
