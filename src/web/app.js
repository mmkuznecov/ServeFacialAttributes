"use strict";
const $ = (id) => document.getElementById(id);
const paths = {
  scan: "M8 3H5Q3 3 3 5V8M16 3H19Q21 3 21 5V8M3 16V19Q3 21 5 21H8M21 16V19Q21 21 19 21H16M9 10V9M15 10V9M9 14Q12 17 15 14",
  activity: "M2 12H7L10 3L14 21L17 12H22",
  box: "M12 2L21 7V17L12 22L3 17V7ZM3 7L12 12L21 7M12 12V22M7.5 4.5L16.5 9.5",
  external: "M6 18L18 6M6 6H18V18",
  arrow: "M4 12H20M14 6L20 12L14 18",
  sliders:
    "M3 7H6M10 7H21M3 17H14M18 17H21M6 7a2 2 0 1 0 4 0a2 2 0 1 0-4 0M14 17a2 2 0 1 0 4 0a2 2 0 1 0-4 0",
  chevron: "M6 9L12 15L18 9",
  upload: "M12 16V3M7 8L12 3L17 8M4 15V19Q4 21 6 21H18Q20 21 20 19V15",
  download: "M12 3V16M7 11L12 16L17 11M4 15V19Q4 21 6 21H18Q20 21 20 19V15",
  expand: "M4 9V4H9M15 4H20V9M4 15V20H9M20 15V20H15",
  frame: "M3 6H6V3H3ZM18 3V6H21V3ZM3 18V21H6V18ZM18 18V21H21V18ZM4.5 6V18M19.5 6V18M6 4.5H18M6 19.5H18",
  points:
    "M4 6a2 2 0 1 0 4 0a2 2 0 1 0-4 0M16 6a2 2 0 1 0 4 0a2 2 0 1 0-4 0M10 12a2 2 0 1 0 4 0a2 2 0 1 0-4 0M4 18a2 2 0 1 0 4 0a2 2 0 1 0-4 0M16 18a2 2 0 1 0 4 0a2 2 0 1 0-4 0",
  plus: "M5 12H19M12 5V19",
  x: "M5 5L19 19M19 5L5 19",
  check: "M4 12L9 17L20 6",
  code: "M7 6L1 12L7 18M17 6L23 12L17 18M14 3L10 21",
  copy: "M8 8H21V21H8ZM16 5V3H3V16H5",
  refresh: "M20 10A8 8 0 1 0 19 16M20 4V10H14",
  cpu: "M5 5H19V19H5ZM9 9H15V15H9ZM9 2V5M15 2V5M9 19V22M15 19V22M2 9H5M2 15H5M19 9H22M19 15H22",
  memory: "M2 6H22V17H2ZM6 10V13M10 10V13M14 10V13M18 10V13M6 17V20M10 17V20M14 17V20M18 17V20",
  timer: "M4 14a8 8 0 1 0 16 0a8 8 0 1 0-16 0M12 14L15 10M10 2H14M18 8L20 6",
  sun: "M7 12a5 5 0 1 0 10 0a5 5 0 1 0-10 0M12 2V4M12 20V22M2 12H4M20 12H22M5 5L6 6M18 18L19 19M5 19L6 18M18 6L19 5",
  focus: "M3 12a9 9 0 1 0 18 0a9 9 0 1 0-18 0M7 12a5 5 0 1 0 10 0a5 5 0 1 0-10 0M12 12h.1",
  contrast: "M3 12a9 9 0 1 0 18 0a9 9 0 1 0-18 0M12 3V21M15 5V19M18 7V17",
};
function icon(name) {
  return (
    '<i aria-hidden="true"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="' +
    paths[name] +
    '"/></svg></i>'
  );
}
document.querySelectorAll("[data-icon]").forEach((i) => (i.outerHTML = icon(i.dataset.icon)));
const escapeText = (text) =>
  String(text)
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;");
const format = (n, precision = 1) =>
  n == null ? "—" : n.toLocaleString("ru-RU", { maximumFractionDigits: precision });
const pad = (n) => String(n).padStart(2, "0");
const samples = [
  ["demo.webp", "Портрет"],
  ["glasses.webp", "В очках"],
  ["group.webp", "Группа"],
  ["angle.webp", "В полоборота"],
  ["lake.jpg", "Пейзаж"],
];
const profiles = {
  fast: "Быстрый анализ",
  detect: "Детекция",
  skin: "Анализ кожи",
  pose_age: "Поза и возраст",
  portrait: "Портрет",
  parsing: "Сегментация",
};
const names = {
  quality: "Качество изображения",
  apparent_skincolor: "Цвет кожи",
  apparent_skincolor_deeplab: "Цвет кожи · DeepLab",
  headpose: "Положение головы",
  pitch: "Наклон вперёд, °",
  yaw: "Поворот, °",
  roll: "Наклон вбок, °",
  glasses: "Очки",
  age: "Возраст",
  beard: "Борода",
  emotions: "Мимика",
  baldness: "Облысение",
  dlib_face_segmentation: "Области лица",
  deeplab_face_segmentation: "Сегментация",
  ita: "Угол ITA",
  arcface: "Вектор ArcFace",
  lum: "Светлота L*",
  hue: "Оттенок h°",
  lum_std: "Разброс светлоты",
  hue_std: "Разброс оттенка",
  skin_pixels: "Пиксели кожи",
  usable_pixels: "После фильтрации",
  sampled_pixels: "В выборке",
  clusters: "Кластеры",
  ita_value: "ITA, °",
};
const errors = {
  unavailable: "нет весов или зависимостей",
  dependency_failed: "недоступна зависимость",
  insufficient_data: "недостаточно данных",
  inference_failed: "ошибка модели",
  invalid_output: "некорректный ответ",
};
const httpErrors = {
  400: "Не удалось прочитать изображение.",
  413: "Превышен лимит 10 МиБ или 12 Мп.",
  415: "Поддерживаются JPEG, PNG и WebP.",
  422: "Проверьте параметры профиля.",
  503: "Сервис занят или детектор недоступен.",
  504: "Время ожидания истекло.",
};
let token = "",
  catalog,
  report,
  selection = 0,
  sample = 0,
  photoFile,
  localURL;
let profile = "fast",
  customFeatures = [],
  limit = 8,
  generation = 0,
  running = false;
let activePage, pollHandle;
function notify(message = "") {
  $("notice").textContent = message;
  $("notice").hidden = !message;
}
async function request(path, options = {}) {
  const headers = new Headers(options.headers);
  if (token) headers.set("Authorization", "Bearer " + token);
  let response;
  try {
    response = await fetch(path, { cache: "no-store", ...options, headers });
  } catch {
    throw Error("Нет соединения с сервисом.");
  }
  if (response.status === 401) {
    if (!$("login").open) $("login").showModal();
    throw Error("Нужен действующий API-ключ.");
  }
  if (!response.ok)
    throw Error(httpErrors[response.status] || "Ошибка сервиса (" + response.status + ").");
  return response;
}
$("login").oncancel = (e) => e.preventDefault();
$("auth").onsubmit = async (e) => {
  e.preventDefault();
  token = $("key").value;
  $("key").value = "";
  await init();
};

function available(name, seen = new Set()) {
  const m = catalog.models[name];
  if (!m || seen.has(name)) return false;
  seen.add(name);
  return m.weights_present && m.requires.every((n) => available(n, new Set(seen)));
}
function renderCatalog() {
  const select = $("profile");
  select.replaceChildren();
  for (const [name, features] of Object.entries(catalog.profiles)) {
    const missing = features.some((n) => !available(n));
    const option = new Option((profiles[name] || name) + (missing ? " · нет весов" : ""), name);
    option.disabled = missing;
    select.add(option);
  }
  select.add(new Option("Свой профиль…", "custom"));
  if (profile === "custom") select.add(new Option("Настроить профиль…", "edit"));
  if (!catalog.profiles[profile] && profile !== "custom") profile = Object.keys(catalog.profiles)[0];
  select.value = profile;
  $("catalog").innerHTML =
    "<table><thead><tr><th>Модель</th><th>Версия</th><th>Тип</th><th>Вход</th><th>Состояние</th></tr></thead><tbody>" +
    Object.entries(catalog.models)
      .map(([name, m]) => {
        const status = m.loaded ? "Загружена" : available(name) ? "Весов не требуется" : "Нет весов";
        const label =
          !m.loaded &&
          m.weights_present &&
          available(name) &&
          !["quality", "ita", "skin"].includes(m.kind)
            ? "Веса на диске"
            : status;
        return (
          "<tr><td>" +
          escapeText(name) +
          (name === catalog.detector ? " · основной" : "") +
          "</td><td>" +
          escapeText(m.version) +
          "</td><td>" +
          escapeText(m.kind) +
          "</td><td>" +
          escapeText(m.requires.join(", ") || (["yunet", "yolo"].includes(m.kind) ? "Кадр" : m.crop)) +
          '</td><td><span class="tag ' +
          (m.loaded ? "ok" : "") +
          '">' +
          label +
          "</span></td></tr>"
        );
      })
      .join("") +
    "</tbody></table>";
}
$("profile").onchange = (e) => {
  if (!["custom", "edit"].includes(e.target.value)) {
    profile = e.target.value;
    renderCatalog();
    analyze();
    return;
  }
  e.target.value = profile;
  const chosen = profile === "custom" ? customFeatures : catalog.profiles[profile];
  $("options").replaceChildren();
  for (const [name, m] of Object.entries(catalog.models)) {
    if (["yunet", "yolo"].includes(m.kind)) continue;
    const el = document.createElement("label"),
      input = document.createElement("input");
    input.type = "checkbox";
    input.value = name;
    input.disabled = !available(name);
    input.checked = chosen.includes(name) && !input.disabled;
    el.append(input, names[name] || name);
    el.title = input.disabled ? "Нет весов" : name;
    $("options").append(el);
  }
  $("limit").value = limit;
  $("custom").showModal();
};
$("cancel").onclick = () => $("custom").close();
$("settings").onsubmit = (e) => {
  e.preventDefault();
  customFeatures = Array.from($("options").querySelectorAll("input:checked"), (el) => el.value);
  limit = Number($("limit").value);
  profile = "custom";
  renderCatalog();
  $("custom").close();
  analyze();
};

function drawMarks() {
  const layer = $("marks");
  layer.replaceChildren();
  if (!report) return;
  const { width, height, faces } = report;
  faces.forEach((face, i) => {
    const [x, y, r, b] = face.bbox;
    if ($("boxes").ariaPressed === "true") {
      const box = document.createElement("button");
      box.className = "frame" + (i === selection ? " active" : "") + (y / height < 0.1 ? " inside" : "");
      box.setAttribute("aria-label", "Лицо " + (i + 1));
      Object.assign(box.style, {
        left: (100 * x) / width + "%",
        top: (100 * y) / height + "%",
        width: (100 * (r - x)) / width + "%",
        height: (100 * (b - y)) / height + "%",
      });
      box.innerHTML = "<b>" + pad(i + 1) + "</b>";
      box.onclick = () => chooseFace(i);
      layer.append(box);
    }
    if ($("points").ariaPressed === "true") {
      face.landmarks.forEach(([a, b]) => {
        const dot = document.createElement("span");
        dot.className = "dot";
        Object.assign(dot.style, { left: (100 * a) / width + "%", top: (100 * b) / height + "%" });
        layer.append(dot);
      });
    }
  });
}
function fit() {
  const stage = $("stage"),
    img = $("photo");
  if (!img.naturalWidth) return;
  const width = Math.min(stage.clientWidth, (stage.clientHeight * img.naturalWidth) / img.naturalHeight);
  $("picture").style.width = width + "px";
  $("picture").style.aspectRatio = img.naturalWidth + "/" + img.naturalHeight;
}
new ResizeObserver(fit).observe($("stage"));
["boxes", "points"].forEach(
  (id) =>
    ($(id).onclick = () => {
      $(id).ariaPressed = String($(id).ariaPressed !== "true");
      drawMarks();
    }),
);
function expand() {
  const full = $("stage").classList.toggle("full");
  $("expand").innerHTML = icon(full ? "x" : "expand");
  $("expand").title = full ? "Свернуть" : "На весь экран";
  $("expand").setAttribute("aria-label", $("expand").title);
}
$("expand").onclick = expand;
document.addEventListener("keydown", (e) => {
  if (e.key === "Escape" && $("stage").classList.contains("full")) expand();
});

function row(title, value, symbol, percent) {
  const level =
    percent == null
      ? ""
      : '<div class="level"><div style="width:' +
        Math.min(100, Math.max(0, percent)) +
        '%"></div></div>';
  return (
    '<div class="row">' +
    (symbol ? icon(symbol) : "") +
    "<span>" +
    escapeText(title) +
    "</span>" +
    level +
    "<b>" +
    escapeText(value) +
    "</b></div>"
  );
}
function block(name, content) {
  return '<div class="block"><h3>' + escapeText(names[name] || name) + "</h3>" + content + "</div>";
}
function feature(name, value) {
  if (name === "age") return block(name, row("Оценка, лет", format(value.age)));
  if (name === "quality") {
    return block(
      name,
      row("Размер лица", value.width + " × " + value.height + " px", "frame") +
        row("Яркость", format(value.mean_luma) + " / 255", "sun", (100 * value.mean_luma) / 255) +
        row("Резкость", format(value.laplacian_variance), "focus") +
        row("Крайние тона", format(value.clipped_fraction * 100, 3) + " %", "contrast"),
    );
  }
  if (value?.labels_png) {
    return block(
      name,
      '<a class="mask" download="labels.png" href="data:image/png;base64,' +
        escapeText(value.labels_png) +
        '">Скачать маску PNG · ' +
        value.width +
        " × " +
        value.height +
        "</a>",
    );
  }
  if (Array.isArray(value)) return block(name, row("Размерность", value.length));
  const entries = value && typeof value === "object" ? Object.entries(value) : [[name, value]];
  return block(
    name,
    entries
      .map(([key, n]) => row(names[key] || key, typeof n === "number" ? format(n, 3) : String(n)))
      .join(""),
  );
}
function chooseFace(index) {
  selection = index;
  drawMarks();
  const f = report.faces[index];
  const [x, y, r, b] = f.bbox;
  const detector =
    { yunet: "YuNet", face_detection: "YOLOv8n-face" }[catalog.detector] || catalog.detector;
  const label = "Лицо " + pad(index + 1);
  const picker =
    report.face_count === 1
      ? "<h3>" + label + "</h3>"
      : '<div class="chooser"><select aria-label="Выбор лица" id="choose">' +
        report.faces
          .map((_, i) => '<option value="' + i + '">Лицо ' + pad(i + 1) + "</option>")
          .join("") +
        "</select>" +
        icon("chevron") +
        "</div>";
  const failed = Object.entries(f.errors)
    .map(
      ([key, reason]) =>
        '<p class="warning">' +
        escapeText((names[key] || key) + " — " + (errors[reason] || reason)) +
        "</p>",
    )
    .join("");
  const summary =
    '<div class="summary"><canvas width="120" height="120" id="crop"></canvas><div class="info">' +
    picker +
    "<p>" +
    escapeText(detector) +
    " · " +
    f.landmarks.length +
    ' точек</p></div><strong title="Уверенность детектора">' +
    icon("check") +
    format(f.confidence * 100) +
    "%</strong></div>";
  const coords =
    row("Левый верхний угол", x + ", " + y) +
    row("Правый нижний угол", r + ", " + b) +
    f.landmarks.map(([a, b], i) => row("Точка " + (i + 1), format(a) + ", " + format(b))).join("");
  $("result").innerHTML =
    summary +
    failed +
    Object.entries(f.results)
      .map(([k, v]) => feature(k, v))
      .join("") +
    '<details class="coords" ' +
    (Object.keys(f.results).length ? "" : "open") +
    "><summary>Координаты" +
    icon("chevron") +
    "</summary>" +
    coords +
    "</details>";
  $("result").scrollTop = 0;
  const side = Math.max(r - x, b - y) * 1.24;
  $("crop")
    .getContext("2d")
    .drawImage($("photo"), (x + r - side) / 2, (y + b - side) / 2, side, side, 0, 0, 120, 120);
  if ($("choose")) {
    $("choose").value = index;
    $("choose").onchange = (e) => chooseFace(Number(e.target.value));
  }
}
function empty(title, text = "") {
  $("result").innerHTML =
    '<div class="empty">' +
    icon("scan") +
    "<h3>" +
    escapeText(title) +
    "</h3>" +
    escapeText(text) +
    "</div>";
}
async function analyze() {
  if (!catalog || !photoFile) return;
  const run = ++generation;
  report = null;
  drawMarks();
  $("save").disabled = true;
  $("count").hidden = true;
  document.querySelector(".result-foot").hidden = true;
  empty("Анализируем фото…");
  if (running) return;
  running = true;
  notify();
  try {
    const params = new URLSearchParams();
    if (profile === "custom") {
      if (customFeatures.length) params.set("features", customFeatures.join(","));
      else params.set("profile", "detect");
      params.set("max_faces", limit);
    } else params.set("profile", profile);
    const start = performance.now();
    const response = await request("/v1/analyze?" + params, {
      method: "POST",
      body: photoFile,
      headers: { "Content-Type": "application/octet-stream" },
    });
    const data = await response.json();
    if (run !== generation) return;
    report = data;
    $("save").disabled = false;
    $("count").hidden = false;
    $("count").textContent = data.face_count;
    $("duration").innerHTML = icon("timer") + Math.round(performance.now() - start) + " мс";
    document.querySelector(".result-foot").hidden = false;
    if (data.face_count) chooseFace(0);
    else empty("Лица не найдены", "Загрузите другое фото или выберите пример.");
  } catch (error) {
    if (run === generation) empty("Не удалось завершить анализ", error.message);
  } finally {
    running = false;
    if (run !== generation) analyze();
    else poll();
  }
}
let loading = 0;
async function showImage(file, index = -1) {
  const id = ++loading;
  let url;
  try {
    if (!file) {
      const response = await fetch("/ui/" + samples[index][0]);
      if (!response.ok) throw Error("Пример недоступен.");
      file = await response.blob();
    }
    if (file.size > 10 * 1024 * 1024) throw Error(httpErrors[413]);
    if (file.type && !["image/jpeg", "image/png", "image/webp"].includes(file.type))
      throw Error(httpErrors[415]);
    url = URL.createObjectURL(file);
    const img = new Image();
    img.src = url;
    await img.decode();
    if (
      img.naturalWidth * img.naturalHeight > 12000000 ||
      Math.max(img.naturalWidth, img.naturalHeight) > 16384
    )
      throw Error(httpErrors[413]);
    if (id !== loading) return;
    if (localURL) URL.revokeObjectURL(localURL);
    localURL = url;
    photoFile = file;
    sample = index;
    $("photo").onload = fit;
    $("photo").src = localURL;
    $("filename").textContent = sample >= 0 ? "Пример " + pad(index + 1) : file.name;
    $("size").textContent = img.naturalWidth + " × " + img.naturalHeight + " px";
    Array.from($("gallery").children).forEach((el, i) => (el.ariaPressed = String(i === index)));
    analyze();
  } catch (e) {
    if (id === loading) notify(e instanceof DOMException ? httpErrors[400] : e.message);
  } finally {
    if (url && url !== localURL) URL.revokeObjectURL(url);
  }
}
samples.forEach(([src, name], i) => {
  const button = document.createElement("button");
  button.title = name;
  button.ariaPressed = String(i === sample);
  button.innerHTML = '<img src="/ui/' + src + '" alt="' + name + '">';
  button.onclick = () => showImage(null, i);
  $("gallery").append(button);
});
document.querySelectorAll("[data-upload]").forEach((btn) => (btn.onclick = () => $("file").click()));
$("file").onchange = (e) => {
  if (e.target.files.length) showImage(e.target.files[0]);
  e.target.value = "";
};
window.ondragover = (e) => {
  e.preventDefault();
  if (activePage === "analysis") $("stage").classList.add("dragging");
};
window.ondragleave = (e) => {
  if (!e.relatedTarget) $("stage").classList.remove("dragging");
};
window.ondrop = (e) => {
  e.preventDefault();
  $("stage").classList.remove("dragging");
  if (activePage === "analysis" && e.dataTransfer.files.length) showImage(e.dataTransfer.files[0]);
};
$("save").onclick = () => {
  const link = document.createElement("a");
  link.href = URL.createObjectURL(
    new Blob([JSON.stringify(report, null, 2)], { type: "application/json" }),
  );
  link.download = "analysis.json";
  link.click();
  setTimeout(() => URL.revokeObjectURL(link.href), 1000);
};
function showText(title, body) {
  $("raw-title").textContent = title;
  $("payload").textContent = body;
  $("copy").innerHTML = icon("copy") + "Копировать";
  $("raw").showModal();
}
$("json").onclick = () => showText("Ответ API", JSON.stringify(report, null, 2));
$("close").onclick = () => $("raw").close();
$("copy").onclick = async () => {
  try {
    await navigator.clipboard.writeText($("payload").textContent);
    $("copy").textContent = "Скопировано";
  } catch {
    window.getSelection().selectAllChildren($("payload"));
    $("copy").textContent = "Скопируйте выделенный текст";
  }
};

const tones = ["#635bf2", "#059e9d", "#da8923", "#3f83e4"];
function graph(values, index, large) {
  if (!values.length) return "";
  const max = Math.max(...values, 1);
  const min = index === 1 ? Math.max(0, Math.min(...values) - max * 0.05) : 0;
  const points = values.map((v, i) => [
    (i * 200) / Math.max(1, values.length - 1),
    38 - (35 * (v - min)) / (max - min),
  ]);
  const id = "g" + index + (large ? "l" : "s");
  const last = points[points.length - 1];
  const line = "M" + points.join(" L");
  return (
    '<svg class="spark" viewBox="0 0 200 40" preserveAspectRatio="none" aria-hidden="true"><defs><linearGradient id="' +
    id +
    '" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="' +
    tones[index] +
    '" stop-opacity=".21"/><stop offset="1" stop-color="' +
    tones[index] +
    '" stop-opacity=".01"/></linearGradient></defs><path d="' +
    line +
    " L" +
    last[0] +
    ' 40 L0 40Z" fill="url(#' +
    id +
    ')"/><path d="' +
    line +
    '" stroke="' +
    tones[index] +
    '" fill="none" vector-effect="non-scaling-stroke" stroke-linejoin="round" stroke-linecap="round" stroke-width="2"/></svg>'
  );
}
const mib = (n) => (n == null ? "—" : format(n / 1048576));
function resources(data) {
  const large = activePage === "resources";
  if (!large && activePage !== "analysis") return;
  const now = data?.current;
  const history = data?.history || [];
  const metrics = [
    ["cpu", "Загрузка CPU", format(now?.cpu_percent), "%", "cpu_percent"],
    ["memory", "Память RSS", mib(now?.rss_bytes), "МиБ", "rss_bytes"],
    ["timer", "Время анализа", format(data?.last_ms), "мс", "last_ms"],
    ["activity", "Запросы", format(data?.requests), "всего", "requests"],
  ];
  $(large ? "charts" : "stats").innerHTML = metrics
    .map(([symbol, label, value, unit, key], i) => {
      const series = history.map((s) => s[key]).filter((v) => v != null);
      if (data && (key === "last_ms" || key === "requests") && data[key] != null) {
        // A request may have finished since the last one-second sample.
        series[Math.max(0, series.length - 1)] = data[key];
      }
      const axis = large
        ? '<div class="axis"><span>Последние ' +
          series.length +
          " с</span><span>Макс. " +
          (series.length
            ? key === "rss_bytes"
              ? mib(Math.max(...series))
              : format(Math.max(...series))
            : "—") +
          "</span></div>"
        : "";
      return (
        '<div class="metric" style="--tone:' +
        tones[i] +
        '"><div class="metric-label">' +
        icon(symbol) +
        label +
        "</div><strong>" +
        value +
        " <small>" +
        unit +
        "</small></strong>" +
        graph(series, i, large) +
        axis +
        "</div>"
      );
    })
    .join("");
  if (!large || !now) return;
  $("uptime").textContent =
    "Время работы · " +
    Math.floor(data.uptime_seconds / 3600) +
    " ч " +
    (Math.floor(data.uptime_seconds / 60) % 60) +
    " мин " +
    (data.uptime_seconds % 60) +
    " с";
  $("details").innerHTML = [
    ["Занято слотов", data.active + " / " + data.capacity],
    ["Потоки ОС", now.threads],
    ["Ошибки анализа HTTP", data.failures],
    ["P95 · до 100 ответов", format(data.p95_ms) + " мс"],
    ["Пик RSS", mib(data.peak_rss_bytes) + " МиБ"],
    [
      "CUDA · тензоры",
      now.cuda_allocated_bytes == null ? "Не активна" : mib(now.cuda_allocated_bytes) + " МиБ",
    ],
    ["CUDA · резерв", now.cuda_reserved_bytes == null ? "—" : mib(now.cuda_reserved_bytes) + " МиБ"],
    ["Обновлено", new Date(now.timestamp * 1000).toLocaleTimeString("ru-RU")],
  ]
    .map(([label, value]) => "<div><span>" + label + "</span><b>" + value + "</b></div>")
    .join("");
}
let latest,
  polling = false;
function status(online) {
  $("status").className = online ? "ok" : "off";
  $("status").textContent = online ? "Сервер онлайн" : "Сервис недоступен";
}
async function poll() {
  clearTimeout(pollHandle);
  if (polling || $("login").open || document.hidden) return;
  polling = true;
  try {
    const response = await request("/v1/resources");
    latest = await response.json();
    resources(latest);
    const ready = await fetch("/health/ready", { cache: "no-store" });
    status(ready.ok);
  } catch {
    status(false);
  }
  polling = false;
  pollHandle = setTimeout(poll, activePage === "resources" ? 1000 : 3000);
}
document.addEventListener("visibilitychange", () => {
  if (!document.hidden) poll();
});
$("metrics").onclick = async (e) => {
  e.preventDefault();
  try {
    showText("Prometheus", await (await request("/metrics")).text());
  } catch (error) {
    notify(error.message);
  }
};
async function loadCatalog() {
  catalog = await (await request("/v1/models")).json();
  renderCatalog();
}
$("reload").onclick = () => loadCatalog().catch((e) => notify(e.message));
function navigate() {
  activePage =
    ["analysis", "models", "resources"].find((name) => location.hash === "#" + name) || "analysis";
  document
    .querySelectorAll("main>section")
    .forEach((section) => (section.hidden = section.id !== activePage));
  document.querySelectorAll("nav a").forEach((a) => {
    if (a.hash === "#" + activePage) a.setAttribute("aria-current", "page");
    else a.removeAttribute("aria-current");
  });
  if (catalog && activePage === "analysis" && !photoFile) showImage(null, 0);
  if (catalog && activePage === "resources") poll();
  if (catalog && activePage === "models" && photoFile) $("reload").click();
  resources(latest);
}
window.onhashchange = navigate;
async function init() {
  try {
    await loadCatalog();
    $("login").close();
    notify();
    navigate();
    if (activePage !== "resources") poll();
  } catch (e) {
    status(false);
    if ($("login").open) {
      $("auth-error").textContent = token ? e.message : "";
      token = "";
    } else notify(e.message);
  }
}
navigate();
init();
