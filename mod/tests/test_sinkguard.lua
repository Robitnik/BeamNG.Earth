-- luajit mod/tests/test_sinkguard.lua  (never under the ground, sinkguard.lua; plan 063)
-- Pure parts (pick, depth, step) and update() with a stub vehicle over a flat ground: a wheel sunk in the ground is
-- lifted once it stays so for HOLD_S (velocity kept, no reset); a car that frees itself is left alone; a node in a
-- kerb's pocket (collision just over it) is lifted; a car far under the ground is set back where it last stood well on
-- it; nothing in a tunnel, over a swap, when fast, or twice within GAP_S; a rebase forgets the place to come back to.
local dir = (arg[0]:match('^(.*)[/\\]') or '.')
local T = dofile(dir .. '/testlib.lua')
local S = dofile(dir .. '/stubs.lua')
local sg = require('beamngEarth/sinkguard')

-- pick: lowest nodes of each quarter
do
  local pts = {}
  for i = 1, 40 do pts[i] = { x = (i % 2 == 0 and 1 or -1) * (1 + i % 3), y = (i % 4 < 2 and 1 or -1) * (1 + i % 5), z = i * 0.01 } end
  local out = sg.pick(pts, { x = 0, y = 1 }, 2)
  T.check(#out == 8, 'two lowest of each of four quarters: ' .. #out)
  local seen = {}
  for _, i in ipairs(out) do T.check(not seen[i], 'no node twice'); seen[i] = true; T.check(i >= 0 and i < 40, 'index 0-based') end
  T.check(#sg.pick({}, { x = 0, y = 1 }, 4) == 0, 'no nodes: nothing')
  local flat = sg.pick({ { x = 1, y = 1, z = 0 } }, { x = 0, y = 0 }, 4)
  T.check(#flat == 1 and flat[1] == 0, 'a zero heading does not break it')
end

-- depth
do
  local d, known = sg.depth({ { x = 0, y = 0, z = 0.0, ground = 0.0 }, { x = 1, y = 0, z = 0.5, ground = 0.0 } })
  T.check(d == 0 and known == 2, 'on the ground: depth 0')
  d = sg.depth({ { x = 0, y = 0, z = -0.28, ground = 0.0 }, { x = 1, y = 0, z = 0.02, ground = 0.0 } })
  T.near(d, 0.28, 1e-9, 'a wheel 0.28 m under it')
  d = sg.depth({ { x = 0, y = 0, z = -0.05, ground = 0.0 } })
  T.check(d == 0, 'a soft tyre a few cm under it is not sunk')
  d, known = sg.depth({ { x = 0, y = 0, z = -5, ground = nil } })
  T.check(d == 0 and known == 0, 'ground unknown (off the block): nothing known')
  d = sg.depth({ { x = 0, y = 0, z = 0.05, ground = 0.0, upHit = 0.2 } })
  T.near(d, 0.2 + sg.POCKET_PAD_M - 0.05, 1e-9, 'a pocket under collision: lifted to its underside and a pad')
  d = sg.depth({ { x = 0, y = 0, z = 0.5, ground = 0.0, upHit = 0.2 } })
  T.check(d == 0, 'collision over a node well above the ground: not a pocket')
end

-- step: persistence, gap, tunnel, deep
do
  local g = sg.new()
  local function look(clock, depth, extra)
    local s = { clock = clock, depth = depth, x = 10, y = 20, z = 100, speed = 2, tunnel = false, free = true }
    for k, v in pairs(extra or {}) do s[k] = v end
    return sg.step(g, s)
  end
  look(0, 0)
  look(0.5, 0)
  T.check(g.lastGood and g.lastGood[3] == 100, 'a good place remembered')
  T.check(look(1.0, 0.25) == nil, 'sunk: not at once')
  T.check(look(1.2, 0.25) == nil, 'sunk 0.2 s: not yet')
  local kind, to = look(1.4, 0.25)
  T.check(kind == 'lift', 'sunk HOLD_S: lifted')
  T.near(to[3], 100.25 + sg.LIFT_PAD_M, 1e-9, 'lifted by the depth and the pad')
  T.check(to[1] == 10 and to[2] == 20, 'on the spot')
  T.check(look(1.5, 0.25) == nil and look(2.0, 0.25) == nil, 'not twice within GAP_S')
  g = sg.new(); look(0, 0)
  look(1.0, 0.25); T.check(look(1.1, 0) == nil, 'freed itself')
  T.check(look(1.5, 0.25) == nil and look(1.7, 0.25) == nil, 'the clock restarts after it freed itself')
  g = sg.new(); look(0, 0)
  look(1.0, 0.3, { tunnel = true }); T.check(look(2.0, 0.3, { tunnel = true }) == nil, 'a tunnel: never')
  g = sg.new(); look(0, 0)
  look(1.0, 0.3, { free = false }); T.check(look(2.0, 0.3, { free = false }) == nil, 'a swap / placement / pause: never')
  g = sg.new(); look(0, nil)
  T.check(look(1, nil) == nil, 'nothing known: nothing')
  -- deep: set back where it last stood well on the ground
  g = sg.new(); look(0, 0, { x = 1, y = 2, z = 50 })
  look(0.6, 0, { x = 3, y = 4, z = 51 })
  look(5, 40, { x = 3, y = 4, z = 11 })
  T.check(look(5.5, 40, { x = 3, y = 4, z = 11 }) == nil, 'deep: not at once')
  kind, to = look(6.1, 40, { x = 3, y = 4, z = 11 })
  T.check(kind == 'deep' and to[1] == 3 and to[2] == 4 and to[3] > 51, 'deep: back at the last good place')
  g = sg.new()
  look(0, 40); T.check(look(2, 40) == nil, 'deep with no good place known: nothing')
  g = sg.new(); look(0, 0, { speed = 40 })
  T.check(g.lastGood == nil, 'a good place is not taken at speed')
end

-- update(): a stub car
do
  local GROUND = 100
  local veh = { id = 7, pos = vec3(0, 0, GROUND + 0.4), vel = vec3(3, 0, 0), up = vec3(0, 0, 1), nodes = {} }
  -- a 2 x 4 grid of wheel-ish nodes at the corners and a roof: node i relative to the car's origin
  local rel = { { -1, -2, -0.35 }, { 1, -2, -0.35 }, { -1, 2, -0.35 }, { 1, 2, -0.35 }, { 0, 0, 0.8 }, { 0, 1, 0.9 },
    { -1, -2, -0.2 }, { 1, 2, -0.2 } }
  for i, r in ipairs(rel) do veh.nodes[i] = vec3(r[1], r[2], r[3]) end
  function veh:getID() return self.id end
  function veh:getPosition() return vec3(self.pos) end
  function veh:getVelocity() return vec3(self.vel) end
  function veh:getDirectionVector() return vec3(0, 1, 0) end
  function veh:getDirectionVectorUp() return self.up end
  function veh:getNodeCount() return #self.nodes end
  function veh:getNodePosition(i) return vec3(self.nodes[i + 1]) end
  veh.scaled = {}
  function veh:applyClusterVelocityScaleAdd(a, scale, x, y, z) self.scaled[#self.scaled + 1] = { scale = scale, x = x, y = y, z = z } end
  local tele = {}
  spawn = { safeTeleport = function(v, pos, rot, a, b, c, d, reset)
    tele[#tele + 1] = { pos = vec3(pos), reset = reset }
    v.pos = vec3(pos.x, pos.y, pos.z)
  end }
  function quatFromDir(d) return { d = d } end
  local pocketAt = nil     -- z of a collision plate over the ground
  function castRayStatic(from, dir_, len)
    if pocketAt and from.z <= pocketAt and pocketAt - from.z <= len then return pocketAt - from.z end
    return len + 1
  end
  local ctx = { getVeh = function() return veh end, groundAt = function() return GROUND end, free = true, anchorId = 1,
    inTunnel = function() return false end }
  local g = sg.new()
  local clock = 0
  local function run(secs)
    local t1 = clock + secs
    while clock < t1 do clock = clock + 0.05; ctx.clock = clock; sg.update(g, ctx) end
  end
  run(1)
  T.check(#tele == 0 and #g.nodes == 8 or #g.nodes == 8, 'picked its nodes (' .. tostring(g.nodes and #g.nodes) .. ')')
  T.check(#tele == 0, 'on the ground: no move')
  veh.pos = vec3(0, 0, GROUND + 0.4 - 0.3)       -- the ground rose 0.3 m under it
  run(0.2); T.check(#tele == 0, 'sunk 0.2 s: not yet')
  run(0.5)
  T.check(#tele == 1, 'sunk: lifted once')
  T.check(tele[1].reset == false, 'no reset (damage kept)')
  T.check(tele[1].pos.z > GROUND + 0.4 - 0.3 + 0.3 - 0.01, 'set up by the depth')
  T.check(#veh.scaled == 1 and veh.scaled[1].x == 3, 'velocity kept')
  run(1); T.check(#tele == 1, 'standing on the ground again: no more moves')
  -- a node in a pocket
  pocketAt = GROUND + 0.25
  veh.pos = vec3(0, 0, GROUND + 0.35 + 0.0); run(3)
  T.check(#tele == 2, 'a pocket under collision: lifted (' .. #tele .. ')')
  pocketAt = nil
  -- fast: nothing
  veh.vel = vec3(40, 0, 0); veh.pos = vec3(0, 0, GROUND - 0.5); local n0 = #tele; run(2)
  T.check(#tele == n0, 'fast: not judged')
  -- deep
  veh.vel = vec3(0, 0, 0); veh.pos = vec3(5, 5, GROUND + 0.4); run(1)
  veh.pos = vec3(5, 5, GROUND - 600); n0 = #tele; run(4)
  T.check(#tele == n0 + 1 and tele[#tele].pos.z > GROUND, 'deep: set back on the ground')
  T.check(veh.scaled[#veh.scaled].x == 0, 'deep: velocity zeroed')
  -- a tunnel
  ctx.inTunnel = function() return true end
  veh.pos = vec3(5, 5, GROUND - 0.5); n0 = #tele; run(3)
  T.check(#tele == n0, 'a tunnel: not judged')
  ctx.inTunnel = function() return false end
  -- off
  sg.setEnabled(false); veh.pos = vec3(5, 5, GROUND - 0.5); n0 = #tele; run(3)
  T.check(#tele == n0, 'switched off: nothing')
  sg.setEnabled(true)
  -- a rebase forgets the place to come back to
  g.lastGood = { 1, 1, 1 }; ctx.anchorId = 2; ctx.clock = clock + 1; g.nextLook = -1; sg.update(g, ctx)
  T.check(g.lastGood == nil or g.lastGood[1] ~= 1, 'a new anchor: the old frame\'s good place is gone')
end

T.done('test_sinkguard')
