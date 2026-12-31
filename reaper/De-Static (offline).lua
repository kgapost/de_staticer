-- Cleans the selected items with clean.py, and adds the result to each of them as a new take.
-- The settings come from the De-Staticer plugin on the take or the track, and can be changed first.
-- Install: Actions > Show action list > New action > Load ReaScript. Leave this file in its
-- folder, because it needs the Python files next to it. Run setup.bat once before.

-- Method can also be live, elaborate or still_peaks, and equalizer or saturator remove nothing: see clean.py.
local TITLE = "De-Static (offline)"
local FIELDS = "combined / gentle / gentler,Strength (%),Mix (%),Pause threshold (dB)," ..
  "Limits: low high (Hz),Auto gain (y/n),Attack (ms),Freeze (y/n),Save removed sound (y/n)," ..
  "Bypass plugin after (y/n),Emphasis low shelf (dB Hz Q),Emphasis bell 1 (dB Hz Q)," ..
  "Emphasis bell 2 (dB Hz Q),Emphasis bell 3 (dB Hz Q),Emphasis high shelf (dB Hz Q)," ..
  "Fill: drive (0 = off) amount tone memory smooth width low-shelf movement,extrawidth=160"

-- The bands of the emphasis: name in the plugin, option of clean.py, normal settings.
local BANDS = { { "low shelf", "--emphasis-low-shelf", "0", "89", "0.7" }, { "bell 1", "--emphasis-bell", "0", "262", "1" },
                { "bell 2", "--emphasis-bell", "0", "775", "1" }, { "bell 3", "--emphasis-bell", "0", "2290", "1" },
                { "high shelf", "--emphasis-high-shelf", "0", "6770", "0.7" } }

local function message(text) reaper.MB(text, TITLE, 0) end

local windows = reaper.GetOS():find("Win") ~= nil
local slash = windows and "\\" or "/"
local here = debug.getinfo(1, "S").source:match("^@(.*)[/\\]")
local python = here .. "/../.venv/" .. (windows and "Scripts/pythonw.exe" or "bin/python")
local runner = here .. "/run_job.py"
if windows then python, runner = python:gsub("/", "\\"), runner:gsub("/", "\\") end

local function read(path)
  local file = io.open(path, "rb")
  if not file then return nil end
  local text = file:read("a")
  file:close()
  return text
end

local function write(path, text)
  local file = io.open(path, "wb")
  if not file then return false end
  file:write(text)
  file:close()
  return true
end

-- The same functions for the plugin on a take or on a track.
local function find_plugin(object, prefix)
  local function call(name, ...) return reaper[prefix .. name](object, ...) end
  for fx = 0, call("_GetCount") - 1 do
    local params = {}
    for p = 0, call("_GetNumParams", fx) - 1 do
      local _, name = call("_GetParamName", fx, p, "")
      params[name] = params[name] or p  -- Reaper adds a Bypass of its own at the end
    end
    if params["Strength"] and params["Pause threshold"] then  -- also when it was renamed
      local function text(name)
        local _, value = call("_GetFormattedParamValue", fx, params[name], "")
        return value
      end
      local function number(name) return text(name):match("%-?[%d%.]+") end
      local bands = {}
      for i, b in ipairs(BANDS) do
        local name = "Emphasis " .. b[1]
        bands[i] = number(name .. " gain") .. " " .. number(name .. " frequency") .. " " .. number(name .. " Q")
      end
      return {
        method = ({ Equalizer = "equalizer", Saturator = "saturator" })[text("Function")] or
                 ({ Gentle = "gentle", Gentler = "gentler" })[text("Mode")] or "combined",
        gain = call("_GetParamNormalized", fx, params["Auto gain"]) > 0.5,
        strength = number("Strength"), pause = number("Pause threshold"),
        low = number("Low limit"), high = number("High limit"), attack = number("Attack"),
        bands = table.concat(bands, ","),
        freeze = call("_GetParamNormalized", fx, params["Freeze"]) > 0.5 and text("Function") == "Remove static",
        fill = table.concat({ number("Fill drive"), number("Fill amount"), number("Fill tone"), number("Fill memory"),
          number("Fill smooth"), number("Fill width"), number("Fill low shelf"), number("Fill movement") }, " "),
        state = function()
          local ok, chunk = call("_GetNamedConfigParm", fx, "vst_chunk")
          return ok and chunk or ""
        end,
        bypass = function() call("_SetEnabled", fx, false) end,
      }
    end
  end
end

local function ask(plugin, names)
  local bands = {}
  for i, b in ipairs(BANDS) do bands[i] = table.concat(b, " ", 3) end
  local from = plugin or { method = "combined", strength = "100", pause = "-30", low = "30",
                           high = "20000", attack = "0", bands = table.concat(bands, ","), freeze = false, gain = true, fill = "0 100 50 50 50 0 0 0" }
  local function yes(b) return b and "y" or "n" end
  local values = table.concat({ from.method, from.strength, "100", from.pause, from.low .. " " .. from.high, yes(from.gain), from.attack,
                                yes(from.freeze), "n", yes(plugin), from.bands, from.fill }, ",")
  local title = TITLE .. ": " .. names .. (plugin and "" or " (no plugin found, normal settings)")
  local ok, answer = reaper.GetUserInputs(title, 16, FIELDS, values)  -- Reaper has no more than 16
  if not ok then return nil end
  local a = {}
  for value in (answer .. ","):gmatch("([^,]*),") do a[#a + 1] = value:match("^%s*(.-)%s*$") end
  local function is_yes(text) return text:lower():sub(1, 1) == "y" end
  local options = { "--method", a[1], "--strength", a[2], "--mix", a[3], "--pause=" .. a[4],
                    "--low", a[5]:match("^%S+") or "30", "--high", a[5]:match("^%S+%s+(%S+)") or "20000", "--attack", a[7] }
  if is_yes(a[6]) then options[#options + 1] = "--auto-gain" end
  for i, b in ipairs(BANDS) do
    options[#options + 1] = b[2]
    for value in a[10 + i]:gmatch("%S+") do options[#options + 1] = value end
  end
  local names, n = { "--fill-drive", "--fill-amount", "--fill-tone", "--fill-memory", "--fill-smooth", "--fill-width", "--fill-lows", "--fill-movement" }, 0
  for value in a[16]:gmatch("%-?[%d%.]+") do
    n = n + 1
    if names[n] then options[#options + 1] = names[n] options[#options + 1] = value end
  end
  return { options = options, name = a[1], freeze = is_yes(a[8]), removed = is_yes(a[9]), bypass = is_yes(a[10]) }
end

-- One entry for every take: its item, take, source file and plugin.
local function collect()
  local works, skipped = {}, {}
  for i = 0, reaper.CountSelectedMediaItems(0) - 1 do
    local item = reaper.GetSelectedMediaItem(0, i)
    local take = reaper.GetActiveTake(item)
    if take then
      local source = reaper.GetMediaItemTake_Source(take)
      if reaper.GetMediaSourceType(source, "") == "WAVE" then
        local track = reaper.GetMediaItem_Track(item)
        works[#works + 1] = { item = item, take = take, file = reaper.GetMediaSourceFileName(source, ""),
                              plugin = find_plugin(take, "TakeFX") or find_plugin(track, "TrackFX"),
                              owner = tostring(track) }
      else
        skipped[#skipped + 1] = reaper.GetTakeName(take)
      end
    end
  end
  return works, skipped
end

local function free_name(folder, name)
  local number, path = 1, nil
  repeat
    path = folder .. slash .. name .. (number > 1 and " " .. number or "")
    number = number + 1
  until not reaper.file_exists(path .. ".wav") and not reaper.file_exists(path .. " removed.wav")
  return path
end

local function add_takes(works, results)
  reaper.Undo_BeginBlock()
  reaper.PreventUIRefresh(1)
  local selected, bypassed = {}, {}
  for i = 0, reaper.CountSelectedMediaItems(0) - 1 do selected[#selected + 1] = reaper.GetSelectedMediaItem(0, i) end
  for _, work in ipairs(works) do
    if results[work.job.index] == "ok" and reaper.ValidatePtr(work.take, "MediaItem_Take*") then
      reaper.SelectAllMediaItems(0, false)
      reaper.SetMediaItemSelected(work.item, true)
      reaper.SetActiveTake(work.take)
      reaper.Main_OnCommand(40639, 0)  -- Take: Duplicate active take. Keeps offset, speed, envelopes and so on.
      local copy = reaper.GetActiveTake(work.item)
      local old = reaper.GetMediaItemTake_Source(copy)
      local source = reaper.PCM_Source_CreateFromFile(work.job.target)
      if copy ~= work.take and source and reaper.SetMediaItemTake_Source(copy, source) then
        reaper.PCM_Source_Destroy(old)
        reaper.GetSetMediaItemTakeInfo_String(copy, "P_NAME",
          reaper.GetTakeName(work.take) .. " - " .. work.job.label, true)
        if work.choice.bypass and work.plugin then work.plugin.bypass() end
      end
    end
  end
  reaper.SelectAllMediaItems(0, false)
  for _, item in ipairs(selected) do
    if reaper.ValidatePtr(item, "MediaItem*") then reaper.SetMediaItemSelected(item, true) end
  end
  reaper.PreventUIRefresh(-1)
  reaper.UpdateArrange()
  reaper.Undo_EndBlock(TITLE, -1)
  reaper.Main_OnCommand(40047, 0)  -- Peaks: Build any missing peaks
end

local function main()
  if not reaper.file_exists(python) then
    return message("Python is not set up yet. Run setup.bat in the folder of de_staticer first.\n\nNot found: " .. python)
  end
  local works, skipped = collect()
  if #skipped > 0 then
    message("These items are not plain WAV files and are left out. Glue them first (Item > Glue items):\n\n" ..
            table.concat(skipped, "\n"))
  end
  if #works == 0 then return message("Select one or more items with WAV files first.") end

  -- Ask once for every track (or take) with its own settings.
  local choices, names = {}, {}
  for _, work in ipairs(works) do
    local p = work.plugin
    work.key = "none"
    if p then
      work.key = table.concat({ p.method, p.strength, p.pause, p.low, p.high, tostring(p.gain), p.attack, p.bands, p.fill }, "|")
      -- A frozen reduction belongs to one plugin.
      if p.freeze then work.key = work.key .. work.owner .. p.state() end
    end
    names[work.key] = names[work.key] and names[work.key] .. ", ..." or reaper.GetTakeName(work.take)
  end
  local id = reaper.genGuid(""):gsub("[{}]", "")
  local job_file = reaper.GetResourcePath() .. slash .. "de_static_" .. id .. ".txt"
  local temporary = { job_file, job_file .. ".status", job_file .. ".cancel" }
  local function clean_up() for _, path in ipairs(temporary) do os.remove(path) end end

  local folder = reaper.GetProjectPath() .. slash .. "De-Static"
  local jobs, lines = {}, {}
  for _, work in ipairs(works) do
    if not choices[work.key] then
      local choice = ask(work.plugin, #names[work.key] > 40 and names[work.key]:sub(1, 40) .. "..." or names[work.key])
      if not choice then return clean_up() end
      if choice.freeze then
        if work.plugin and work.plugin.freeze then  -- the reduction that is frozen in the plugin
          local path = job_file .. "." .. #temporary .. ".state"
          temporary[#temporary + 1] = path
          write(path, work.plugin.state())
          choice.options[#choice.options + 1] = "--frozen"
          choice.options[#choice.options + 1] = path
        else
          choice.options[#choice.options + 1] = "--freeze"
        end
        choice.name = "frozen"
      end
      choices[work.key] = choice
    end
    local choice = choices[work.key]
    work.choice = choice
    local key = work.file .. "|" .. work.key
    if not jobs[key] then  -- several items can use the same file
      local stem = work.file:match("([^/\\]+)%.[^.]*$") or "audio"
      local path = free_name(folder, stem .. " - " .. choice.name)
      while jobs[path] do path = path .. "_" end
      jobs[path] = true
      lines[#lines + 1] = table.concat({ work.file, path .. ".wav", choice.removed and path .. " removed.wav" or "",
                                         table.unpack(choice.options) }, "\t")
      jobs[key] = { index = #lines, target = path .. ".wav", label = choice.name, stem = stem }
    end
    work.job = jobs[key]
  end

  if not write(job_file, table.concat(lines, "\n") .. "\n") then return message("Cannot write " .. job_file) end
  reaper.ExecProcess(('"%s" "%s" "%s"'):format(python, runner, job_file), -1)  -- goes on in the background

  local started = reaper.time_precise()
  local project = reaper.EnumProjects(-1)
  gfx.init(TITLE, 460, 90)
  gfx.setfont(1, "Arial", 16)

  local function wait()
    local results = {}
    for line in (read(job_file .. ".status") or ""):gmatch("([^\n]*)\n") do results[#results + 1] = line end
    local seconds = reaper.time_precise() - started
    if #results >= #lines then
      gfx.quit()
      clean_up()
      if reaper.EnumProjects(-1) ~= project then
        return message("Another project is open now, so no takes were added. The cleaned files are in:\n\n" .. folder)
      end
      add_takes(works, results)
      local problems = {}
      for _, line in ipairs(results) do
        if line ~= "ok" then problems[#problems + 1] = line:gsub("^error ", "") end
      end
      if #problems > 0 then message(#problems .. " file(s) could not be cleaned:\n\n" .. table.concat(problems, "\n\n")) end
      return
    end
    if not read(job_file .. ".status") and seconds > 60 then
      gfx.quit()
      write(job_file .. ".cancel", "")
      return message("Python did not start. Run setup.bat in the folder of de_staticer again.")
    end
    if gfx.getchar() < 0 then  -- the window was closed
      write(job_file .. ".cancel", "")
      return
    end
    gfx.set(0.07, 0.09, 0.11)
    gfx.rect(0, 0, gfx.w, gfx.h)
    gfx.set(0.8, 0.83, 0.86)
    gfx.x, gfx.y = 16, 14
    gfx.drawstr(("Cleaning file %d of %d, %.0f s"):format(#results + 1, #lines, seconds))
    gfx.x, gfx.y = 16, 38
    gfx.drawstr("Close this window to stop.")
    gfx.set(0.22, 0.53, 0.9)
    gfx.rect(16, 68, (gfx.w - 32) * #results / #lines, 6)
    gfx.update()
    reaper.defer(wait)
  end
  wait()
end

main()
