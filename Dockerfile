# syntax=docker/dockerfile:1
# r-memory HTTP server image (MCP Streamable HTTP at POST /mcp included).
#   docker build -t r-memory .
#   docker run -d -p 127.0.0.1:8767:8767 -v r-memory-data:/data r-memory
FROM oven/bun:1 AS build
WORKDIR /app
COPY package.json bun.lock tsconfig.json ./
COPY src ./src
# --ignore-scripts: better-sqlite3's native build is not needed under the
# Bun runtime (bun:sqlite is used instead) and does not compile against
# Bun's current V8 headers; usearch/sqlite-vec ship prebuilt binaries.
RUN bun install --frozen-lockfile --ignore-scripts && bun run build \
 && rm -rf node_modules && bun install --production --frozen-lockfile --ignore-scripts

FROM oven/bun:1-slim
WORKDIR /app
ENV NODE_ENV=production \
    RMEM_HOST=0.0.0.0 \
    RMEM_PORT=8767 \
    RMEM_DB=/data/r-memory.db
COPY --from=build /app/dist ./dist
COPY --from=build /app/node_modules ./node_modules
COPY package.json ./
RUN mkdir -p /data && chown bun:bun /data
USER bun
EXPOSE 8767
VOLUME ["/data"]
ENTRYPOINT ["bun", "dist/server.js"]
