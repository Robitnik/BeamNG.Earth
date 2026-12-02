-- Never under the ground (plan 063; the user, 2026-12-02, Police nad Metují: a wheel "chewed" under the drawn asphalt at a
-- kerb). The tyres roll on the hidden terrain block (2 m lattice; the drawn roads are render-only) and on the sidewalks'
-- shells; both are rebuilt under a moving car (be:reloadCollision on every block follow, the provisional block replaced
-- by the graded one, the sidewalk colliders arriving: roads.lua ROLL_* notes the engine trapping rolling wheels, "wheels
-- sunk 0.28 m, stuck for good"). The other guards act only after a 3 m fall (edgeguard, deckguard, drophold); a car
-- stuck a few centimetres under the surface was never caught.
--
-- Our own car only, every LOOK_S: a handful of its lowest nodes (SAMPLE_PER_QUAD in each quarter of the car, picked
-- once per vehicle while it stands level) against
--   ground  the terrain block's height under each node (ctx.groundAt, nil off the block): a node SINK_M or more under
--           it is sunk by that depth
--   pocket  a node within POCKET_NEAR_M over the ground with solid collision (castRayStatic up, POCKET_RAY_M) right over it:
--           in the shell between a sidewalk's slab and the ground, as sunk by the ray's distance + POCKET_PAD_M
-- Sunk for HOLD_S (the engine's own push-out gets that long, nothing is done to a car that frees itself):
--   lift    the car is set up by the depth + LIFT_PAD_M on the spot, no reset (damage kept), velocity kept
--   deep    DEEP_M or more under the ground for DEEP_HOLD_S (fell through): set back where it last stood well on the
--           ground (every GOOD_EVERY_S while nothing is sunk), velocity zeroed
-- Never inside a tunnel (ambience.inTunnel: ctx.inTunnel), over a swap, a placement or a pause, and at most one move per
-- GAP_S. Nothing is called while the car is faster than FAST_MS (a trapped car stands still). Pure parts (pick, depth,
-- step) are tested under luajit: mod/tests/test_sinkguard.lua.
local M = {}

M.ON = true
M.LOOK_S = 0.2
M.SAMPLE_PER_QUAD = 4
M.SINK_M = 0.10             -- a node this far under the ground is sunk (a soft tyre's bottom reads a few cm under it)
M.POCKET_NEAR_M = 0.30      -- the pocket test only for nodes this near over the ground ...
M.POCKET_RAY_M = 0.35       -- ... with solid collision this close over them
M.POCKET_PAD_M = 0.15       -- m over the collision's underside the car is lifted to
M.HOLD_S = 0.35
M.LIFT_PAD_M = 0.05
M.LIFT_MAX_M = 1.0          -- a deeper sink than this is the deep rule's
M.DEEP_M = 3.0
M.DEEP_HOLD_S = 1.0
M.GOOD_EVERY_S = 0.5
M.GAP_S = 2.0
M.FAST_MS = 25
M.MIN_UP = 0.9              -- nodes are picked while the car's up vector is at least this vertical
M.MAX_STEP_S = 0.5          -- an older previous look measures nothing (the guard was off meanwhile)

local sqrt, min, max = math.sqrt, math.min, math.max

function M.setEnabled(on) M.ON = on ~= false end

function M.new()
  return { vehId = nil, nodes = nil, nextLook = -math.huge, sinkT = nil, deepT = nil, lastGood = nil, goodAt = -math.huge,
    lastMove = -math.huge, lifts = 0, deeps = 0, looks = 0, worst = 0, last = nil }
end

-- Pure: the indices of the lowest per-quarter nodes. pts = { { x, y, z } ... } (index i + 1 = node i) relative to anything
-- (the car's own frame at rest), fwd { x, y } its forward direction. Returns { node index (0-based) ... }.
function M.pick(pts, fwd, per)
  local n = #pts
  if n == 0 then return {} end
  local cx, cy = 0, 0
  for i = 1, n do cx, cy = cx + pts[i].x, cy + pts[i].y end
  cx, cy = cx / n, cy / n
  local fx, fy = fwd.x, fwd.y
  local fl = sqrt(fx * fx + fy * fy)
  if fl < 1e-6 then fx, fy, fl = 0, 1, 1 end
  fx, fy = fx / fl, fy / fl
  local quads = { {}, {}, {}, {} }
  for i = 1, n do
    local dx, dy = pts[i].x - cx, pts[i].y - cy
    local a, b = dx * fx + dy * fy, dx * fy - dy * fx
    local q = (a >= 0 and 1 or 2) + (b >= 0 and 0 or 2)
    local t = quads[q]
    t[#t + 1] = i
  end
  local out = {}
  for q = 1, 4 do
    local t = quads[q]
    table.sort(t, function(u, v) return pts[u].z < pts[v].z end)
    for k = 1, min(per, #t) do out[#out + 1] = t[k] - 1 end
  end
  return out
end

-- Pure: how far under the ground the sampled nodes are. samples = { { x, y, z, ground (nil: unknown), upHit (m to
-- collision straight over it, nil: none) } ... }. Returns the deepest depth (m, 0 when none is under) and the number of
-- nodes whose ground was known.
function M.depth(samples)
  local deepest, known = 0, 0
  for _, s in ipairs(samples) do
    if s.ground then
      known = known + 1
      local d = s.ground - s.z
      if d >= M.SINK_M then
        if d > deepest then deepest = d end
      elseif s.z - s.ground <= M.POCKET_NEAR_M and s.upHit and s.upHit <= M.POCKET_RAY_M then
        local p = s.upHit + M.POCKET_PAD_M - (s.z - s.ground)   -- up to the collision's underside, and the pad over it
        if p > deepest then deepest = p end
      end
    end
  end
  return deepest, known
end

-- Pure: one look. s = { clock, depth (nil: nothing known / not to be judged), x, y, z, speed, tunnel, free }. Returns
-- kind ('lift' | 'deep' | nil), the target { x, y, z }.
function M.step(g, s)
  local clock = s.clock
  if s.depth == nil or s.tunnel or s.free == false then
    g.sinkT, g.deepT = nil, nil
    return nil
  end
  if s.depth < M.SINK_M * 0.5 then            -- standing well on the ground: a place to come back to
    g.sinkT, g.deepT = nil, nil
    if clock - g.goodAt >= M.GOOD_EVERY_S and (s.speed or 0) < M.FAST_MS then
      g.lastGood, g.goodAt = { s.x, s.y, s.z }, clock
    end
    return nil
  end
  if s.depth < M.SINK_M then return nil end   -- in between: neither
  g.worst = max(g.worst, s.depth)
  g.sinkT = g.sinkT or clock
  if s.depth >= M.DEEP_M then
    g.deepT = g.deepT or clock
  else
    g.deepT = nil
  end
  if clock - g.lastMove < M.GAP_S then return nil end
  if g.deepT and clock - g.deepT >= M.DEEP_HOLD_S and g.lastGood then
    g.lastMove, g.sinkT, g.deepT = clock, nil, nil
    g.deeps = g.deeps + 1
    return 'deep', { g.lastGood[1], g.lastGood[2], g.lastGood[3] + 0.5 }
  end
  if s.depth < M.LIFT_MAX_M and clock - g.sinkT >= M.HOLD_S then
    g.lastMove, g.sinkT = clock, nil
    g.lifts = g.lifts + 1
    return 'lift', { s.x, s.y, s.z + s.depth + M.LIFT_PAD_M }
  end
  return nil
end

-- The engine side, each frame (core.lua): ctx { clock, getVeh, groundAt, inTunnel, free } (free false: placed, paused or a
-- swap running: not judged).
function M.update(g, ctx)
  if not M.ON then return end
  local clock = ctx.clock
  if clock < g.nextLook then return end
  g.nextLook = clock + M.LOOK_S
  if g.anchorId ~= ctx.anchorId then   -- a rebase moves the frame: the place to come back to is in the old one
    g.anchorId, g.lastGood, g.sinkT, g.deepT = ctx.anchorId, nil, nil, nil
  end
  local veh = ctx.getVeh()
  if not veh then g.vehId, g.nodes = nil, nil; return end
  local id = veh:getID()
  local p = veh:getPosition()
  local vel = veh:getVelocity()
  local speed = sqrt(vel.x * vel.x + vel.y * vel.y + vel.z * vel.z)
  if g.vehId ~= id then g.vehId, g.nodes = id, nil end
  if not g.nodes then
    local up = veh:getDirectionVectorUp()
    if up.z < M.MIN_UP then return end
    local n = veh:getNodeCount()
    local pts = {}
    for i = 0, n - 1 do
      local q = veh:getNodePosition(i)
      pts[i + 1] = { x = q.x, y = q.y, z = q.z }
    end
    local d = veh:getDirectionVector()
    g.nodes = M.pick(pts, { x = d.x, y = d.y }, M.SAMPLE_PER_QUAD)
    g.nodeCount = n
  end
  if speed > M.FAST_MS then g.sinkT, g.deepT = nil, nil; return end
  local samples = {}
  local ray = rawget(_G, 'castRayStatic')
  for k, i in ipairs(g.nodes) do
    local q = veh:getNodePosition(i)
    local x, y, z = p.x + q.x, p.y + q.y, p.z + q.z
    local gr = ctx.groundAt(x, y)
    local s = { x = x, y = y, z = z, ground = gr }
    if gr and ray and z - gr >= -M.SINK_M and z - gr <= M.POCKET_NEAR_M then
      local d = ray(vec3(x, y, z + 0.02), vec3(0, 0, 1), M.POCKET_RAY_M)
      if d and d < M.POCKET_RAY_M then s.upHit = d + 0.02 end
    end
    samples[k] = s
  end
  local depth, known = M.depth(samples)
  g.looks = g.looks + 1
  local tunnel = ctx.inTunnel and ctx.inTunnel(p.x, p.y, p.z + 1) or false
  local kind, to = M.step(g, { clock = clock, depth = known > 0 and depth or nil, x = p.x, y = p.y, z = p.z,
    speed = speed, tunnel = tunnel, free = ctx.free })
  g.last = { at = clock, depth = depth, known = known, speed = speed }
  if not kind then return end
  local dir = veh:getDirectionVector()
  dir = vec3(dir.x, dir.y, 0)
  if dir:length() < 1e-3 then dir = vec3(0, 1, 0) end
  log('W', 'beamngEarth', string.format('sink guard: %s (depth %.2f m, %.1f m/s, %s s after a terrain commit) at '
    .. '(%.1f, %.1f, %.2f) -> z %.2f', kind, depth, speed, ctx.sinceCommit and string.format('%.1f', ctx.sinceCommit) or '-',
    p.x, p.y, p.z, to[3]))
  -- no reset (damage kept): the game's own upright-recovery call, as edgeguard.lua
  spawn.safeTeleport(veh, vec3(to[1], to[2], to[3]), quatFromDir(dir:normalized()), nil, nil, nil, nil, false)
  if kind == 'deep' then
    veh:applyClusterVelocityScaleAdd(-1, 0, 0, 0, 0)
  else
    veh:applyClusterVelocityScaleAdd(-1, 0, vel.x, vel.y, vel.z)
  end
  g.nodes = nil   -- (the pick is of the car as it stands; a damaged car's lowest nodes change)
end

-- For the console / perf summary.
function M.status(g)
  return { lifts = g.lifts, deeps = g.deeps, looks = g.looks, worst = g.worst, last = g.last }
end

return M
