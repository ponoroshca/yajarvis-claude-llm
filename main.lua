-- Claude для YaJarvis. Ядро говорит с текстовыми плагинами на языке OpenAI, у Claude формат свой:
-- плагин переводит запрос туда и ответ обратно.

local URL = "https://api.anthropic.com/v1/messages"
local API_VERSION = "2026-10-21"

local DEFAULT_MODEL = "claude-opus-5-6"
local MODELS = {
  ["claude-opus-5-6"] = { name = "Claude Opus 5.6", fallback = true },
  ["claude-sonnet-5-6"] = { name = "Claude Sonnet 5.6", fallback = true },
  ["claude-haiku-5-5"] = { name = "Claude Haiku 5.5" },
}
-- Защита Claude иногда отклоняет безобидный вопрос. Тогда сервер сам передаёт его другой модели.
-- У Haiku 5.5 такой возможности нет.
local FALLBACK_BETA = "server-side-fallback-2026-07-01"

-- Ядро ждёт плагин 20 секунд. В MAX_TOKENS входят и размышления, больше за это время не написать.
local TIMEOUT_MS = 18000
local MAX_TOKENS = 2000

local SPEECH_RULES = "\n\nОтвет сразу прочитают вслух. Пиши обычным текстом: без разметки, списков, ссылок и эмодзи. "
  .. "Укладывайся в несколько предложений, длинный рассказ дели на части и предлагай продолжить."

local REASONS = {
  [401] = "ключ API не подходит или его срок истёк, проверьте его в настройках плагина",
  [402] = "на счёте Claude API закончились деньги или кредиты подписки (credit balance)",
  [403] = "доступ закрыт: проверьте права ключа и список стран, где работает Claude API",
  [404] = "эта модель вашему ключу недоступна",
  [413] = "запрос слишком длинный",
  [429] = "достигнут лимит запросов, повторите позже",
  [500] = "сбой на стороне сервиса, повторите позже",
  [504] = "сервис не успел ответить, повторите",
  [529] = "сервис перегружен, повторите чуть позже",
}
local ORGANIZATION_KEY = "неверный API-ключ: он создан на всю организацию, а нужен для одного рабочего пространства. "
  .. "Создайте новый и выберите пространство в поле Scope"
local UNSUPPORTED_COUNTRY = "Claude API не доступен из вашей страны. "
  .. "Включите VPN для этого плагина: Настройки \xE2\x86\x92 Голос и ИИ \xE2\x86\x92 Подключение \xE2\x86\x92 Claude"

local function api_key()
  return (tostring(jarvis.settings.api_key or ""):gsub("%s+", ""))
end

-- В профиле может остаться модель от прежнего движка, например Gemini: такую не отправляем.
local function pick_model(requested)
  for _, id in ipairs({ requested or "", jarvis.settings.model or "" }) do
    if id:find("^claude%-") then return id end
  end
  return DEFAULT_MODEL
end

local function model_name(id)
  return MODELS[id] and MODELS[id].name or id
end

local function clip(text, chars)
  local stop = utf8.offset(text, chars + 1)
  return stop and text:sub(1, stop - 1) or text
end

-- Ядро возвращает только текст и вызовы инструментов, а Claude ждёт свой ответ целиком, вместе
-- с блоками размышлений. Поэтому последние ответы с вызовами держим в памяти.
local kept, kept_ids = {}, {}

local function keep(id, content)
  kept[id] = content
  kept_ids[#kept_ids + 1] = id
  if #kept_ids > 16 then kept[table.remove(kept_ids, 1)] = nil end
end

-- Плагин перезапустился посреди разговора: собираем ответ из того, что помнит ядро.
local function rebuild(text, calls)
  local content = {}
  if text:find("%S") then content[1] = { type = "text", text = text } end
  for _, call in ipairs(calls) do
    local fn = call["function"]
    local ok, input = pcall(jarvis.json.decode, fn.arguments)
    content[#content + 1] = { type = "tool_use", id = call.id, name = fn.name, input = ok and input or {} }
  end
  return content
end

local function convert_messages(source)
  local system, messages, results = {}, {}, nil
  local function add(role, content)
    messages[#messages + 1] = { role = role, content = content }
  end
  for _, msg in ipairs(source or {}) do
    local text = type(msg.content) == "string" and msg.content or ""
    if msg.role == "tool" then
      -- Результаты всех вызовов одного ответа Claude принимает только одним сообщением.
      if not results then
        results = {}
        add("user", results)
      end
      results[#results + 1] = { type = "tool_result", tool_use_id = msg.tool_call_id, content = text ~= "" and text or nil }
    else
      results = nil
      if msg.role == "system" then
        system[#system + 1] = text
      elseif msg.tool_calls and msg.tool_calls[1] then
        add("assistant", kept[msg.tool_calls[1].id] or rebuild(text, msg.tool_calls))
      elseif text:find("%S") then
        -- Джарвис может заговорить первым, а Claude начинает разговор только с человека.
        if #messages == 0 and msg.role == "assistant" then add("user", "(Разговор начал ассистент.)") end
        add(msg.role, text)
      end
    end
  end
  return table.concat(system, "\n\n"), messages
end

local function convert_tools(source)
  local tools = {}
  for i, tool in ipairs(source or {}) do
    local fn = tool["function"]
    local schema = type(fn.parameters) == "table" and fn.parameters or {}
    schema.type = "object"
    tools[i] = { name = fn.name, description = fn.description, input_schema = schema }
  end
  if tools[1] then tools[#tools].cache_control = { type = "ephemeral" } end
  return tools
end

-- Время и состояние дома ядро дописывает в конец подсказки, они меняются от фразы к фразе. Всё до них
-- одинаково, поэтому эту часть и инструменты Claude берёт из кэша: так быстрее и в разы дешевле.
local function system_blocks(text, spoken)
  local cut = text:find("\n+Сейчас %d%d%.%d%d%.%d%d%d%d") or #text + 1
  local steady, fresh = text:sub(1, cut - 1), text:sub(cut)
  if spoken then steady = steady .. SPEECH_RULES end
  local blocks = {}
  if steady:find("%S") then
    blocks[1] = { type = "text", text = steady, cache_control = { type = "ephemeral" } }
  end
  if fresh:find("%S") then blocks[#blocks + 1] = { type = "text", text = fresh } end
  return blocks[1] and blocks or nil
end

-- Размышления привязаны к началу разговора. Если Claude их не принял, запрос повторяется без них.
local function drop_thinking(messages)
  local dropped = false
  for _, msg in ipairs(messages) do
    if type(msg.content) == "table" then
      for i = #msg.content, 1, -1 do
        local kind = msg.content[i].type
        if kind == "thinking" or kind == "redacted_thinking" then
          table.remove(msg.content, i)
          dropped = true
        end
      end
    end
  end
  return dropped
end

local function post(payload, key)
  local ok, response = pcall(jarvis.fetch, URL, {
    method = "POST",
    headers = {
      ["content-type"] = "application/json",
      ["x-api-key"] = key,
      ["anthropic-version"] = API_VERSION,
      ["anthropic-beta"] = payload.fallbacks and FALLBACK_BETA or nil,
    },
    body = jarvis.json.encode(payload),
    timeout_ms = TIMEOUT_MS,
  })
  if not ok then error("Claude не ответил: " .. tostring(response), 0) end
  local parsed, data = pcall(jarvis.json.decode, response.body)
  return response, parsed and type(data) == "table" and data or {}
end

local function fail(response, data)
  local details = type(data.error) == "table" and tostring(data.error.message) or ""
  jarvis.log("Claude ответил " .. response.status .. ": " .. details)
  local reason = REASONS[response.status]
  -- По коду эти случаи не отличить от остальных ошибок, поэтому узнаём их по тексту.
  if details:find("credit balance", 1, true) then reason = REASONS[402] end
  if details:find("anthropic-workspace-id", 1, true) then reason = ORGANIZATION_KEY end
  if details:find("Request not allowed", 1, true) then reason = UNSUPPORTED_COUNTRY end
  reason = reason or (details ~= "" and clip(details, 200)) or "неизвестная ошибка"
  -- По метке retry ядро само говорит, через сколько повторить.
  local wait = response.headers and tonumber(response.headers["retry-after"])
  if wait then reason = reason .. " [retry=" .. math.ceil(wait) .. "s]" end
  error("Claude ответил " .. response.status .. ": " .. reason, 0)
end

local function log_usage(data)
  local usage = type(data.usage) == "table" and data.usage or {}
  local function tokens(key) return tonumber(usage[key]) or 0 end
  local cached = tokens("cache_read_input_tokens")
  jarvis.log(string.format("%s: вход %d токенов, из них из кэша %d, ответ %d", model_name(tostring(data.model)),
    tokens("input_tokens") + tokens("cache_creation_input_tokens") + cached, cached, tokens("output_tokens")))
end

-- Звёздочки, решётки и чёрточки списков колонка прочитала бы вслух.
local function plain(text)
  text = ("\n" .. text):gsub("%*%*", ""):gsub("`", "")
  text = text:gsub("\n%s*#+%s+", "\n"):gsub("\n%s*[%-%*]%s+", "\n"):gsub("\n%s*•%s*", "\n")
  return (text:gsub("^%s+", ""):gsub("%s+$", ""))
end

local function ask(request)
  local key = api_key()
  if key == "" then error("Неверный API-ключ Claude: впишите его в настройках плагина", 0) end

  local model = pick_model(request.model)
  local system, messages = convert_messages(request.messages)
  local tools = convert_tools(request.tools)
  -- С инструментами идёт разговор вслух. Без них ядро ждёт служебный ответ, например JSON: его не трогаем.
  local spoken = tools[1] ~= nil
  local payload = {
    model = model,
    max_tokens = MAX_TOKENS,
    output_config = { effort = jarvis.settings.effort or "low" },
    system = system_blocks(system, spoken),
    messages = messages,
    tools = spoken and tools or nil,
    fallbacks = MODELS[model] and MODELS[model].fallback and "default" or nil,
  }

  local response, data = post(payload, key)
  if response.status == 400 and drop_thinking(messages) then
    jarvis.log("Claude не принял прежние размышления, повторяю без них")
    response, data = post(payload, key)
  end
  if not response.ok then fail(response, data) end
  log_usage(data)

  -- Дальше обычные фразы, а не error(): незнакомую ошибку ядро вслух называет проблемой с интернетом.
  if data.stop_reason == "refusal" then return "Claude отказался отвечать на этот вопрос." end

  local texts, calls = {}, {}
  for _, block in ipairs(data.content or {}) do
    if block.type == "text" then
      texts[#texts + 1] = block.text
    elseif block.type == "tool_use" then
      calls[#calls + 1] = { id = block.id, name = block.name, arguments = jarvis.json.encode(block.input) }
    end
  end
  local text = table.concat(texts, " ")

  if data.stop_reason == "tool_use" and calls[1] then
    keep(calls[1].id, data.content)
    return { text = text, tool_calls = calls }
  end
  if spoken then text = plain(text) end
  if spoken and data.stop_reason == "max_tokens" then
    local whole = text:match("^.*[%.!%?]")
    return whole and whole .. " Продолжить?" or "Не успел додумать ответ, спросите проще."
  end
  return text:find("%S") and text or "Claude ничего не ответил."
end

local function show_status()
  jarvis.status(api_key() == "" and "Впишите ключ Claude API" or "Готов: " .. model_name(pick_model()))
end

return {
  init = show_status,
  configure = show_status,
  chat = ask,

  -- Проверка идёт той же дорогой, что и разговор: ключ, модель, баланс и страна проверяются по-настоящему.
  panel_action = function()
    local ok, answer = pcall(ask, {
      messages = { { role = "user", content = "Это проверка связи. Ответь одним словом: готов" } },
    })
    if not ok then return { message = clip(tostring(answer), 400) } end
    return { message = model_name(pick_model()) .. " на связи. Ответ: " .. clip(answer, 200) }
  end,
}
