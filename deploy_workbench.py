"""在指定网卡上临时分享 SO-101 工作台。按 Ctrl+C 关闭公网入口。

在仓库根目录运行：uv run --no-sync python deploy_workbench.py <本机网卡的 IPv4 地址>
"""
import argparse
from contextlib import closing
from http.client import HTTPConnection, HTTPException
from ipaddress import IPv4Address
import json
import secrets
from urllib.parse import urlsplit

from flask import Response, abort, jsonify, request, session
from werkzeug.serving import make_server

from embodied_project.workbench.server import catalog, create_app


MANAGE_PAGE = """<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<title>打开工作台</title><p id="status">正在打开工作台…</p>
<script>
(async () => {
  const key = location.hash.slice(1);
  history.replaceState(null, '', location.pathname);
  if (!key) { location.replace('/'); return; }
  try {
    const result = await fetch(location.pathname, {
      method: 'POST', headers: {'Content-Type':'application/json'}, body: JSON.stringify(key)
    });
    if (result.ok) { location.replace('/'); return; }
    document.getElementById('status').textContent = '链接已失效，请使用终端里本次启动的管理链接。';
  } catch {
    document.getElementById('status').textContent = '工作台连接失败，请重新打开管理链接。';
  }
})();
</script></html>"""


def local_workbench_running(port):
    with closing(HTTPConnection("127.0.0.1", port, timeout=3)) as conn:
        try:
            conn.request("GET", "/api/catalog")
        except ConnectionRefusedError:
            return False
        with conn.getresponse() as reply:
            if reply.status == 200 and reply.headers.get_content_type() == "application/json":
                if json.loads(reply.read(1024 * 1024)) == json.loads(json.dumps(catalog())):
                    return True
    raise ValueError(f"无法确认 127.0.0.1:{port} 上的工作台，请检查 --local-port。")


def forward_api(port):
    # The running workbench owns job state, report locks and video exports.
    uri = urlsplit(request.environ["RAW_URI"])
    target = uri.path + ("?" + uri.query if uri.query else "")
    headers = {k: request.headers[k] for k in (
        "Accept", "Content-Type", "Range", "If-Range", "If-None-Match", "If-Modified-Since"
    ) if k in request.headers}
    if "Origin" in request.headers:
        headers["Origin"] = f"http://127.0.0.1:{port}"
    body = request.get_data(cache=False)
    conn = HTTPConnection("127.0.0.1", port, timeout=240)
    try:
        conn.request(request.method, target, body=body or None, headers=headers)
        upstream = conn.getresponse()
    except (OSError, HTTPException):
        conn.close()
        return jsonify(error="本机工作台连接中断。"), 502
    response_headers = {k: upstream.headers[k] for k in (
        "Content-Type", "Content-Length", "Content-Range", "Accept-Ranges", "Content-Disposition",
        "Content-Encoding", "Cache-Control", "ETag", "Last-Modified"
    ) if k in upstream.headers}
    response = Response(iter(lambda: upstream.read(65536), b""), upstream.status, response_headers)
    response.call_on_close(upstream.close)
    response.call_on_close(conn.close)
    return response


def shared_app(address, port, local_port):
    reuse_local = local_workbench_running(local_port)
    app = create_app()
    app.config.update(TRUSTED_HOSTS=[address], SECRET_KEY=secrets.token_bytes(32),
                      SESSION_COOKIE_NAME=f"so101_manage_{port}", SESSION_COOKIE_SAMESITE="Strict")
    invite = secrets.token_urlsafe(32)

    @app.route("/share", methods=["GET", "POST"])
    def management_link():
        if request.method in {"GET", "HEAD"}:
            return Response(MANAGE_PAGE, mimetype="text/html",
                            headers={"Cache-Control": "no-store", "Referrer-Policy": "no-referrer"})
        token = request.get_json(silent=True)
        if not isinstance(token, str) or not secrets.compare_digest(token.encode(), invite.encode()):
            abort(403)
        session["manage"] = True
        return "", 204

    @app.before_request
    def share_request():
        if request.method not in {"GET", "HEAD", "OPTIONS"}:
            if request.headers.get("Origin") != request.host_url.rstrip("/"):
                abort(403)
            if request.endpoint != "management_link" and not session.get("manage"):
                return jsonify(error="请先打开终端里的免密码管理链接。"), 403
        if reuse_local and request.path.startswith("/api/"):
            return forward_api(local_port)

    return app, invite


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("address", type=IPv4Address, help="要分享的本机网卡 IPv4 地址")
    parser.add_argument("--port", type=int, default=8765, help="对外端口，默认 8765")
    parser.add_argument("--local-port", type=int, default=8765, help="已有本机工作台的端口，默认 8765")
    args = parser.parse_args()
    if args.address.is_unspecified or args.address.is_multicast:
        parser.error("请填写网卡上的具体 IPv4 地址。")
    if not all(1 <= p <= 65535 for p in (args.port, args.local_port)):
        parser.error("端口应在 1 至 65535 之间。")
    address = str(args.address)
    try:
        app, invite = shared_app(address, args.port, args.local_port)
        with make_server(address, args.port, app, threaded=True) as server:
            base = f"http://{address}" if args.port == 80 else f"http://{address}:{args.port}"
            print(f"工作台首页  {base}/\n免密码管理  {base}/share#{invite}\n按 Ctrl+C 停止分享。", flush=True)
            server.serve_forever()
    except KeyboardInterrupt:
        pass
    except (OSError, HTTPException, ValueError) as exc:
        parser.exit(1, f"启动失败：{exc}\n")


if __name__ == "__main__":
    main()
