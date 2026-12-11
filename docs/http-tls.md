# HTTP server: TLS and remote access

`r-memory-serve` speaks plain HTTP and is localhost-first by design: it
binds `127.0.0.1` by default, rejects non-loopback `Host` headers on
loopback binds, and has no built-in TLS. For remote or multi-device
access, terminate TLS in a reverse proxy in front of it and keep the
server bound to loopback.

## Caddy

```caddyfile
memory.example.com {
    reverse_proxy 127.0.0.1:8767
}
```

## nginx

```nginx
server {
    listen 443 ssl;
    server_name memory.example.com;
    ssl_certificate     /etc/letsencrypt/live/memory.example.com/fullchain.pem;
    ssl_certificate_key /etc/letsencrypt/live/memory.example.com/privkey.pem;

    location / {
        proxy_pass http://127.0.0.1:8767;
        proxy_set_header Host $host;
        proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;
        proxy_set_header X-Forwarded-Proto $scheme;
    }
}
```

Notes:

- Keep `RMEM_AUTH_TOKEN` (admin) and `RMEM_READONLY_TOKEN` (read-only)
  set in production. Behind a proxy that adds its own authentication,
  still require the bearer tokens — defense in depth.
- The proxy's `Host` header reaches the server unchanged; with the
  default loopback bind, only loopback hostnames are accepted. If you
  bind a non-loopback interface directly (`--host 0.0.0.0`), the server
  accepts any Host — put TLS and authentication in front of it.
- MCP over HTTP is `POST /mcp` (Streamable HTTP, JSON-RPC). The same
  routes are available under the `/api/v1` prefix; `GET /routes` lists
  the full surface.
