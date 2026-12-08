/**
 * CareGuardian 중계 API
 *   POST /alerts                    젯슨이 판정 스냅샷 업로드 (X-Edge-Key)
 *   GET  /alerts                    앱이 최신 판정 조회        (X-App-Key)
 *   POST /alerts/{id}/resolution    앱이 대응 결과 회신        (X-App-Key)
 *   GET  /health                    상태 확인 (인증 불필요, 젯슨 연결 여부 포함)
 *
 *   /api/v1/*                       젯슨 메인 서버로 전달 (Workers VPC → Cloudflare Tunnel)
 *     젯슨은 공유기 뒤에 있어 폰이 직접 닿지 못한다. 인증·데이터는 전부 젯슨이 판단하고,
 *     여기서는 전달만 한다. 단, 젯슨이 응답하지 않을 때는 최근에 로그인이 확인된 사람에게만
 *     **그 사람이 마지막으로 받은** 판정 목록을 대신 돌려준다 (센터마다 보이는 어르신이 달라서
 *     사람별로 따로 둔다. 판정 시각이 그대로라 앱에 '오래된 정보'로 표시된다).
 *
 * 헤더 이름은 HTTP 표준대로 대소문자 무관하게 처리된다.
 * (기존 수집 서버가 대소문자를 구분해 Python 표준 라이브러리가 403을 맞던 문제를 피함)
 */
const json = (obj, status = 200) =>
  new Response(JSON.stringify(obj), {
    status,
    headers: { "content-type": "application/json; charset=utf-8" },
  });

const RETENTION_DAYS = 30;

// ── 젯슨 메인 서버 전달 ──
const API_PREFIX = "/api/v1";
const JETSON_TIMEOUT_MS = 12000;               // 앱 제한(15초)보다 짧게 → 앱이 대신 받은 응답을 볼 수 있다
const TOKEN_TRUST_MS = 3 * 86400000;           // 젯슨이 꺼졌을 때 '최근 확인된 로그인'으로 인정하는 기간
const feedKey = (tokenHash) => `feed:${tokenHash}`;   // 센터마다 목록이 달라 사람별로 둔다
// 폰에서 온 요청에 과도기 공용 키가 붙어 있어도 젯슨에 넘기지 않는다 (공개 경로는 로그인 세션만)
const DROP_HEADERS = ["x-edge-key", "x-app-key", "cookie", "host"];

const sha256 = async (text) => {
  const buf = await crypto.subtle.digest("SHA-256", new TextEncoder().encode(text));
  return [...new Uint8Array(buf)].map((b) => b.toString(16).padStart(2, "0")).join("");
};

const bearerOf = (request) => {
  const h = request.headers.get("Authorization") || "";
  return /^bearer\s+/i.test(h) ? h.replace(/^bearer\s+/i, "").trim() : null;
};

async function callJetson(env, path, request, body) {
  const headers = new Headers(request.headers);
  for (const h of DROP_HEADERS) headers.delete(h);
  const url = new URL(request.url);
  const init = { method: request.method, headers, body, redirect: "manual" };
  // 호스트 이름은 라우팅에 쓰이지 않는다 (VPC 서비스에 등록한 127.0.0.1:8000 으로 간다)
  const target = `http://jetson${path}${url.search}`;
  let timer;
  const timeout = new Promise((_, reject) => {
    timer = setTimeout(() => reject(new Error("timeout")), JETSON_TIMEOUT_MS);
  });
  try {
    return await Promise.race([env.JETSON.fetch(target, init), timeout]);
  } finally {
    clearTimeout(timer);
  }
}

async function proxyApi(request, env, ctx, path) {
  const method = request.method.toUpperCase();
  const token = bearerOf(request);
  const tokenHash = token ? await sha256(token) : null;
  const isFeed = method === "GET" && path === `${API_PREFIX}/alerts`;
  const body = method === "GET" || method === "HEAD" ? undefined : await request.arrayBuffer();

  let res;
  try {
    res = await callJetson(env, path, request, body);
  } catch (e) {
    res = null;
  }

  if (res && res.status < 500) {
    const text = await res.text();
    if (tokenHash) {
      if (res.status === 401 || (path === `${API_PREFIX}/auth/logout` && res.ok)) {
        ctx.waitUntil(env.DB.batch([
          env.DB.prepare("DELETE FROM api_tokens WHERE token_hash = ?1").bind(tokenHash),
          env.DB.prepare("DELETE FROM api_cache WHERE key = ?1").bind(feedKey(tokenHash)),
        ]));
      } else if (res.ok) {
        // 확인된 로그인을 기록 (한 시간에 한 번만 갱신해 쓰기 횟수를 아낀다)
        const now = Date.now();
        ctx.waitUntil((async () => {
          const r = await env.DB.prepare(
            `INSERT INTO api_tokens (token_hash, expires_at) VALUES (?1, ?2)
             ON CONFLICT(token_hash) DO UPDATE SET expires_at = excluded.expires_at
             WHERE api_tokens.expires_at < excluded.expires_at - 3600000`
          ).bind(tokenHash, now + TOKEN_TRUST_MS).run();
          if (r.meta?.changes) {
            // 그 김에 기한이 지난 로그인과 그 사람의 목록을 정리한다
            await env.DB.batch([
              env.DB.prepare("DELETE FROM api_tokens WHERE expires_at < ?1").bind(now),
              env.DB.prepare(
                `DELETE FROM api_cache WHERE key LIKE 'feed:%'
                   AND substr(key, 6) NOT IN (SELECT token_hash FROM api_tokens)`),
            ]);
          }
        })());
      }
    }
    if (isFeed && res.ok && tokenHash) {
      ctx.waitUntil((async () => {
        let feed;
        try { feed = JSON.parse(text); } catch { return; }
        if (!feed.updated) return;
        const h = await sha256(text);
        await env.DB.prepare(
          `INSERT INTO api_cache (key, body, body_hash, saved_at) VALUES (?1, ?2, ?3, ?4)
           ON CONFLICT(key) DO UPDATE SET body = excluded.body, body_hash = excluded.body_hash,
             saved_at = excluded.saved_at
           WHERE api_cache.body_hash <> excluded.body_hash`
        ).bind(feedKey(tokenHash), text, h, Date.now()).run();
      })());
    }
    const out = new Headers({ "cache-control": "no-store", "x-served-from": "jetson" });
    const ct = res.headers.get("content-type");
    if (ct) out.set("content-type", ct);
    return new Response(text, { status: res.status, headers: out });
  }

  // 젯슨이 응답하지 않음 (꺼짐·터널 끊김·5xx)
  if (isFeed && tokenHash) {
    const row = await env.DB.prepare(
      `SELECT c.body, c.saved_at FROM api_cache c, api_tokens t
        WHERE c.key = ?1 AND t.token_hash = ?2 AND t.expires_at > ?3`
    ).bind(feedKey(tokenHash), tokenHash, Date.now()).first();
    if (row) {
      return new Response(row.body, {
        status: 200,
        headers: {
          "content-type": "application/json; charset=utf-8",
          "cache-control": "no-store",
          "x-served-from": "cache",
          "x-cache-saved-at": String(row.saved_at),
        },
      });
    }
  }
  return json({ detail: "서버(젯슨)에 연결할 수 없습니다. 잠시 후 다시 시도해 주세요." }, 503);
}

export default {
  async fetch(request, env, ctx) {
    const url = new URL(request.url);
    const path = url.pathname.replace(/\/+$/, "") || "/";
    const method = request.method.toUpperCase();

    if (path === "/health") {
      let jetson = "down";
      try {
        const r = await callJetson(env, "/health", new Request("http://jetson/health"));
        jetson = r.ok ? "up" : `http ${r.status}`;
      } catch (e) {
        jetson = "down";
      }
      return json({ status: "ok", ts: Date.now(), jetson });
    }

    if (path === API_PREFIX || path.startsWith(`${API_PREFIX}/`)) {
      try {
        return await proxyApi(request, env, ctx, path);
      } catch (e) {
        return json({ detail: "중계 오류" }, 502);
      }
    }

    // Headers.get()은 대소문자를 구분하지 않는다.
    const edgeKey = request.headers.get("X-Edge-Key");
    const appKey = request.headers.get("X-App-Key");
    const okEdge = env.EDGE_KEY && edgeKey === env.EDGE_KEY;
    const okApp = env.APP_KEY && appKey === env.APP_KEY;

    try {
      // ── 젯슨 → 판정 업로드 ──
      if (path === "/alerts" && method === "POST") {
        if (!okEdge) return json({ error: "unauthorized" }, 401);
        const body = await request.json();
        const feedId = body.feedId;
        const elderId = body.elders?.[0]?.id ?? "unknown";
        if (!feedId) return json({ error: "feedId required" }, 400);

        const now = Date.now();
        await env.DB.prepare(
          `INSERT INTO feeds (feed_id, elder_id, generated_at, received_at, payload)
           VALUES (?1, ?2, ?3, ?4, ?5)
           ON CONFLICT(feed_id) DO UPDATE SET
             generated_at = excluded.generated_at,
             received_at  = excluded.received_at,
             payload      = excluded.payload`
        ).bind(feedId, elderId, body.generatedAt ?? now, now, JSON.stringify(body)).run();

        // 보존 기간 지난 스냅샷 정리
        await env.DB.prepare("DELETE FROM feeds WHERE generated_at < ?1")
          .bind(now - RETENTION_DAYS * 86400000).run();

        return json({ ok: true, feedId, alerts: body.alerts?.length ?? 0 });
      }

      // ── 앱 → 최신 판정 조회 ──
      if (path === "/alerts" && method === "GET") {
        if (!okApp) return json({ error: "unauthorized" }, 401);
        const since = Number(url.searchParams.get("since") || 0);

        // 어르신마다 가장 최신 스냅샷 하나씩을 골라 합친다.
        // (젯슨이 여러 대여도, 한 대가 여러 명을 담당해도 모두 보인다)
        const { results: rows } = await env.DB.prepare(
          `SELECT f.elder_id, f.payload, f.generated_at
             FROM feeds f
             JOIN (SELECT elder_id, MAX(generated_at) AS g FROM feeds GROUP BY elder_id) m
               ON f.elder_id = m.elder_id AND f.generated_at = m.g
            ORDER BY f.generated_at DESC`
        ).all();
        if (!rows || rows.length === 0) return json({ updated: false, since });

        // since 이후 갱신된 것이 하나도 없으면 앱은 받을 게 없다.
        const newest = Math.max(...rows.map((r) => r.generated_at));
        if (newest <= since) return json({ updated: false, since });

        const feed = { generatedAt: newest, sync: null, elders: [], alerts: [], logs: {}, wake: {} };
        for (const r of rows) {
          let part;
          try { part = JSON.parse(r.payload); } catch { continue; }
          if (!feed.sync) feed.sync = part.sync ?? null;
          for (const e of part.elders ?? []) feed.elders.push(e);
          for (const a of part.alerts ?? []) feed.alerts.push(a);
          for (const [k, v] of Object.entries(part.logs ?? {})) feed.logs[k] = v;
          for (const [k, v] of Object.entries(part.wake ?? {})) feed.wake[k] = v;
        }
        // 어르신·알림 id 중복 제거 (앱 목록 key 충돌 방지)
        const uniq = (arr) => { const m = new Map(); for (const x of arr) if (x?.id) m.set(x.id, x); return [...m.values()]; };
        feed.elders = uniq(feed.elders);
        feed.alerts = uniq(feed.alerts);
        feed.sync = feed.sync ?? { lastSyncAt: newest, signal: "STRONG", syncing: false };

        // 이미 대응 완료된 알림에 결과를 붙여 중복 대응을 막는다
        const ids = (feed.alerts ?? []).map((a) => a.id);
        if (ids.length) {
          const marks = ids.map(() => "?").join(",");
          const { results } = await env.DB.prepare(
            `SELECT * FROM resolutions WHERE alert_id IN (${marks})`
          ).bind(...ids).all();
          const byId = Object.fromEntries((results ?? []).map((r) => [r.alert_id, r]));
          feed.alerts = feed.alerts.map((a) =>
            byId[a.id]
              ? { ...a, resolution: {
                    outcome: byId[a.id].outcome,
                    note: byId[a.id].note,
                    workerName: byId[a.id].worker_name,
                    resolvedAt: byId[a.id].resolved_at,
                  } }
              : a
          );
        }
        return json({ updated: true, ...feed });
      }

      // ── 앱 → 대응 결과 회신 ──
      const m = path.match(/^\/alerts\/([^/]+)\/resolution$/);
      if (m && method === "POST") {
        if (!okApp) return json({ error: "unauthorized" }, 401);
        const b = await request.json();
        if (!b.outcome) return json({ error: "outcome required" }, 400);
        await env.DB.prepare(
          `INSERT INTO resolutions (alert_id, elder_id, outcome, note, worker_name, resolved_at)
           VALUES (?1, ?2, ?3, ?4, ?5, ?6)
           ON CONFLICT(alert_id) DO UPDATE SET
             outcome = excluded.outcome, note = excluded.note,
             worker_name = excluded.worker_name, resolved_at = excluded.resolved_at`
        ).bind(decodeURIComponent(m[1]), b.elderId ?? null, b.outcome, b.note ?? null,
               b.workerName ?? null, b.resolvedAt ?? Date.now()).run();
        return json({ ok: true });
      }

      return json({ error: "not found" }, 404);
    } catch (e) {
      return json({ error: String(e) }, 500);
    }
  },
};
