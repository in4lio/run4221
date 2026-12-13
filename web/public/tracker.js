(() => {
  const root = document.getElementById("races42");
  const view = document.scrollingElement;
  const body = root.querySelector("tbody");
  const restore = root.querySelector(".rt-restore");
  const topBar = root.querySelector(".rt-top");

  const seriesIcons = new Map([
    ["World Marathon Majors", "majors"],
    ["SuperHalfs Originals", "originals"],
    ["SuperHalfs EUROPA", "europa"],
  ]);
  function seriesImage(name) {
    if (!seriesIcons.has(name)) return makeIcon("award");
    const img = document.createElement("img");
    img.alt = "";
    img.width = 14;
    img.height = 14;
    img.src = "assets/" + seriesIcons.get(name) + ".png";
    return img;
  }
  const locationButton = root.querySelector("#rt-location"),
    seriesButton = root.querySelector("#rt-series"),
    statusButton = root.querySelector("#rt-status");
  const openOnly = root.querySelector("#rt-open-only");
  const places = root.querySelector("#rt-places"),
    seriesList = root.querySelector("#rt-series-list");
  const allSeries = seriesList.querySelector(".rt-any");
  const clear = root.querySelector(".rt-clear");

  const geography = new Map([
    ["Africa", ["Egypt", "Ethiopia", "Kenya", "Morocco", "South Africa", "Tanzania"]],
    [
      "Asia",
      [
        "China",
        "India",
        "Indonesia",
        "Japan",
        "Singapore",
        "South Korea",
        "Thailand",
        "Turkey",
        "United Arab Emirates",
      ],
    ],
    [
      "Europe",
      [
        "Albania",
        "Andorra",
        "Austria",
        "Belgium",
        "Bosnia and Herzegovina",
        "Bulgaria",
        "Croatia",
        "Cyprus",
        "Czech Republic",
        "Czechia",
        "Denmark",
        "Estonia",
        "Finland",
        "France",
        "Germany",
        "Greece",
        "Hungary",
        "Iceland",
        "Ireland",
        "Italy",
        "Latvia",
        "Liechtenstein",
        "Lithuania",
        "Luxembourg",
        "Malta",
        "Monaco",
        "Montenegro",
        "Netherlands",
        "North Macedonia",
        "Norway",
        "Poland",
        "Portugal",
        "Romania",
        "Serbia",
        "Slovakia",
        "Slovenia",
        "Spain",
        "Sweden",
        "Switzerland",
        "Turkey",
        "Ukraine",
        "United Kingdom",
      ],
    ],
    ["North America", ["Canada", "Mexico", "United States"]],
    ["Oceania", ["Australia", "New Zealand"]],
    ["South America", ["Argentina", "Brazil", "Chile", "Colombia", "Peru"]],
  ]);
  let races = [];
  let checks = [];
  const labels = new Map([
    ["open", ["open", "Open", 0]],
    ["announced", ["announced", "Scheduled", 1]],
    ["waitlist", ["waitlist", "Waitlist", 2]],
    ["sold_out", ["sold", "Sold out", 3]],
    ["closed", ["closed", "Closed", 4]],
  ]);
  const statusOf = (post) => labels.get(post.status) || ["unknown", "Unknown", 5];
  const byRecent = (a, b) => a.order - b.order;
  const collator = new Intl.Collator("en", { numeric: true, sensitivity: "base" });
  const known = [...seriesIcons.keys()];
  const priority = (n) => (seriesIcons.has(n) ? known.indexOf(n) : known.length);
  const compare = {
    recent: byRecent,
    name: (a, b) => collator.compare(a.name, b.name),
    km: (a, b) => a.km - b.km,
    date: (a, b) => a.startTime - b.startTime,
    status: (a, b) => statusOf(a)[2] - statusOf(b)[2],
  };

  const dueOf = (race) =>
    (race.status === "open" && race.closeAt) || (race.status === "announced" && race.openAt) || "";
  const dueAt = (r) => {
    const at = Date.parse(dueOf(r).replace(" ", "T").replace(" ", ""));
    return Number.isNaN(at) ? Infinity : at;
  };
  const byDue = (a, b) => {
    const x = dueAt(a),
      y = dueAt(b);
    return x === y ? 0 : x - y;
  };
  const named = {
    recent: "Latest updates first",
    name: "Race",
    km: "Distance",
    date: "Race date",
    status: "Registration status",
  };
  const fmt = new Intl.DateTimeFormat("en-GB", {
    day: "numeric",
    month: "short",
    year: "numeric",
    timeZone: "UTC",
  });
  const day = (value) => new Date(value + "T12:00:00Z");
  const date = (dates) =>
    (dates.length === 2
      ? fmt.formatRange(day(dates[0]), day(dates[1]))
      : fmt.format(day(dates[0]))
    ).replaceAll("Sept", "Sep");
  function localDate(value, withZone = false) {
    const iso = value.replace(" ", "T").replace(" ", "");
    const time = document.createElement("time"),
      dayPart = document.createElement("span");
    time.dateTime = iso;
    dayPart.textContent = date([iso.slice(0, 10)]).replace("Sept", "Sep");
    time.append(dayPart);
    if (iso.length > 10) {
      const clock = document.createElement("span");
      clock.textContent =
        iso.slice(11, 16) + (withZone && /[+-]\d{2}:\d{2}$/.test(iso) ? " UTC" + iso.slice(-6) : "");
      time.append(withZone ? ", " : " ", clock);
    }
    return time;
  }
  const buttons = [...root.querySelectorAll("button[data-sort]")];
  const rows = new Map();

  const highlight = root.querySelector(".rt-highlight input");
  const highlightKey = "run4221.latestPost";
  let previousVisit = null;

  function highlightUpdates(toggled = false) {
    // The feed uses sortable UTC timestamps, even for posts without a Telegram ID.
    const latest = races.reduce((max, r) => (r.stamp > max ? r.stamp : max), "");
    try {
      if (toggled) {
        if (highlight.checked) localStorage.setItem(highlightKey, latest);
        else localStorage.removeItem(highlightKey);
      }
      const saved = localStorage.getItem(highlightKey);
      // Advance the marker for the next visit, keeping this page's baseline fixed.
      previousVisit = saved ? previousVisit ?? saved : null;
      if (saved && latest > saved) localStorage.setItem(highlightKey, latest);
      highlight.disabled = !saved && !latest;
    } catch {
      previousVisit = null;
      highlight.disabled = true;
      highlight.parentElement.title = "Highlighting needs access to storage in this browser.";
    }
    highlight.checked = !!previousVisit;
    for (const race of races) {
      const [row] = rows.get(race.id);
      const updated = !!previousVisit && race.stamp > previousVisit;
      row.classList.toggle("rt-updated", updated);
      const name = row.querySelector(".rt-name");
      if (updated) name.setAttribute("aria-description", "Updated since your last visit");
      else name.removeAttribute("aria-description");
    }
  }
  highlight.addEventListener("change", () => highlightUpdates(true));
  window.addEventListener("storage", (event) => {
    if (event.key === highlightKey || event.key === null) highlightUpdates();
  });

  const defaultFilters = { region: "", nation: "", series: [], openOnly: false };
  let state = { field: "recent", dir: 1, open: null, ...defaultFilters };
  function makeIcon(name) {
    const ns = "http://www.w3.org/2000/svg";
    const svg = document.createElementNS(ns, "svg");
    const use = document.createElementNS(ns, "use");
    use.setAttribute("href", "assets/icons.svg#" + name);
    svg.setAttribute("aria-hidden", "true");
    svg.append(use);
    return svg;
  }
  function expand(id) {
    state.open = id;
    for (const [key, [main, extra]] of rows) {
      const current = id === key;
      main.classList.toggle("rt-current", current);
      main.querySelector("button").setAttribute("aria-expanded", String(current));
      extra.hidden = !current;
    }
  }
  function makeRow(p) {
    const part = document.getElementById("rt-item").content.cloneNode(true);
    const [main, extra] = part.children;
    const get = (selector) => part.querySelector(selector);
    const [key, label] = statusOf(p);
    main.dataset.id = p.id;
    main.dataset.status = key;
    extra.id = "details-" + p.id.replace(".", "-");
    get(".rt-name").setAttribute("aria-controls", extra.id);
    get(".rt-name").textContent = p.name;
    get(".rt-city").textContent = p.place;
    if (p.series) {
      const badge = document.createElement("span");
      badge.className = "rt-emblem";
      badge.setAttribute("role", "img");
      badge.setAttribute("aria-label", p.series);
      badge.dataset.series = p.series;
      badge.title = p.series;
      badge.append(seriesImage(p.series));
      const start = Math.max(p.name.lastIndexOf(" "), p.name.lastIndexOf("-")) + 1;
      const end = document.createElement("span");
      end.className = "rt-name-end";
      end.append(p.name.slice(start), badge);
      get(".rt-name").replaceChildren(p.name.slice(0, start), end);
    }

    get(".rt-dist span").textContent = p.km ?? "—";
    if (!p.km) get(".rt-dist .rt-wide").remove();
    if (p.dates.length) {
      const full = date(p.dates);
      get(".rt-dmy").textContent = full.slice(0, -5);
      get(".rt-year").textContent = full.slice(-4);
    } else get(".rt-dmy").textContent = "TBA";
    get(".rt-word").textContent = label;
    const due = dueOf(p);
    if (due) {
      const verb = document.createElement("span");
      verb.className = "rt-verb";
      verb.textContent = p.closeAt ? "Closes" : "Opens";
      get(".rt-deadline").append(verb, " ", localDate(due));
    }

    const category = p.km === 42.2 ? "Marathon" : p.km === 21.1 ? "Half marathon" : "";
    const news = {
      open: p.closeAt ? "Registration closes" : "Registration is open",
      announced: p.openAt ? "Registration opens" : "Registration scheduled",
      closed: p.closeAt ? "Registration closed" : "Registration is closed",
      waitlist: "Waitlist available",
      sold: "Sold out",
      unknown: "Registration status unknown",
    };
    get(".rt-note").textContent = [p.series, category, news[key]].filter(Boolean).join(" · ");
    const detail = due || (key === "closed" && p.closeAt);
    if (detail) get(".rt-note").append(" ", localDate(detail, true));
    if (p.official) get(".rt-home").href = p.official;
    else get(".rt-home").remove();
    const register = get(".rt-register");
    if (!p.registration) register.remove();
    else {
      register.href = p.registration;
      if (["open", "announced", "waitlist"].includes(key)) {
        register.classList.add("rt-go");
        register.parentNode.prepend(register);
      }
    }

    if (p.msg) get(".rt-post").href = "https://t.me/run4221/" + p.msg;
    else get(".rt-post").remove();
    main.addEventListener("click", () => {
      const before = main.getBoundingClientRect().top;
      expand(state.open === p.id ? null : p.id);
      view.scrollTop += main.getBoundingClientRect().top - before;
      if (state.open) {
        const limit = window.innerHeight;
        const lost = extra.getBoundingClientRect().bottom - limit;
        if (lost > 0) view.scrollTop += lost + 6;
      }
    });
    rows.set(p.id, [main, extra]);
  }
  const triggers = [locationButton, seriesButton, statusButton];
  function toggleMenu(next = null) {
    for (const trigger of triggers) {
      const menu = document.getElementById(trigger.getAttribute("aria-controls"));
      menu.hidden = trigger !== next;
      trigger.setAttribute("aria-expanded", String(!menu.hidden));
      if (!menu.hidden) menu.scrollTop = 0;
    }
  }
  for (const trigger of triggers) {
    trigger.addEventListener("click", () =>
      toggleMenu(trigger.getAttribute("aria-expanded") === "true" ? null : trigger),
    );
  }
  document.addEventListener("pointerdown", (e) => {
    if (!root.querySelector(".rt-filters").contains(e.target)) toggleMenu();
  });
  document.addEventListener("focusin", (e) => {
    if (!root.querySelector(".rt-filters").contains(e.target)) toggleMenu();
  });
  root.addEventListener("keydown", (e) => {
    const trigger = triggers.find((el) => el.getAttribute("aria-expanded") === "true");
    if (!trigger) return;
    if (e.key === "Escape") {
      e.preventDefault();
      toggleMenu();
      trigger.focus({ preventScroll: true });
      return;
    }
    if (e.altKey || e.ctrlKey || e.metaKey) return;
    const menu = document.getElementById(trigger.getAttribute("aria-controls"));
    const items = [...menu.querySelectorAll("button:enabled,input:enabled")];
    const at = items.indexOf(document.activeElement);
    if (at < 0 && document.activeElement !== trigger) return;
    let next;
    if (e.key === "ArrowDown") next = items[Math.min(at + 1, items.length - 1)];
    else if (e.key === "ArrowUp") next = at > 0 ? items[at - 1] : trigger;
    else if (e.key === "Home") next = items[0];
    else if (e.key === "End") next = items[items.length - 1];
    else if (e.key.length === 1 && e.key !== " ") {
      const letter = e.key.toLowerCase();
      const hit = (el) =>
        (el.closest("label") || el).textContent.trim().toLowerCase().startsWith(letter);
      next = items.slice(at + 1).find(hit) || items.find(hit);
    }
    if (next) {
      e.preventDefault();
      next.focus();
    }
  });
  const placeButtons = [];
  function makeLocation(parent, name, kind) {
    const option = document.createElement("button");
    option.type = "button";
    option.className = "rt-option";
    option.value = name;
    option.append(name || "All locations", makeIcon("check"));
    option.addEventListener("click", () => {
      toggleMenu();
      locationButton.focus({ preventScroll: true });
      update({ region: kind === "region" ? name : "", nation: kind === "nation" ? name : "" });
    });
    placeButtons.push(option);
    parent.append(option);
  }

  function populateFilters() {
    const countries = [...new Set(races.map((r) => r.country))].sort(collator.compare);
    const regions = [...geography.keys()].filter((k) =>
      geography.get(k).some((x) => countries.includes(x)),
    );
    if (!countries.includes(state.nation)) state.nation = "";
    if (!regions.includes(state.region)) state.region = "";
    places.replaceChildren();
    placeButtons.length = 0;
    makeLocation(places, "", "");
    for (const [options, kind] of [
      [regions, "region"],
      [countries, "nation"],
    ]) {
      if (!options.length) continue;
      const group = document.createElement("div");
      group.className = "rt-group";
      for (const name of options) makeLocation(group, name, kind);
      places.append(group);
    }
    seriesList.replaceChildren(allSeries);
    const seriesNames = [...new Set(races.map((r) => r.series).filter(Boolean))].sort(
      (a, b) => priority(a) - priority(b) || collator.compare(a, b),
    );

    state.series = state.series.filter((s) => seriesNames.includes(s));
    checks = seriesNames.map((name) => {
      const row = document.createElement("label"),
        icon = document.createElement("span"),
        input = document.createElement("input");
      row.className = "rt-option";
      icon.className = "rt-emblem";
      icon.dataset.series = name;
      icon.append(seriesImage(name));
      input.type = "checkbox";
      input.value = name;
      input.addEventListener("change", () =>
        update({ series: checks.filter((c) => c.checked).map((c) => c.value) }),
      );
      row.append(icon, name, input);
      seriesList.append(row);
      return input;
    });
  }
  allSeries.addEventListener("click", () => {
    toggleMenu();
    seriesButton.focus({ preventScroll: true });
    update({ series: [] });
  });
  openOnly.addEventListener("change", () => update({ openOnly: openOnly.checked }));
  function applyFilters() {
    const { region, nation, series } = state;
    const countries = geography.get(region);
    const place = nation || region;
    locationButton.querySelector("span").textContent = place || "All locations";
    locationButton.classList.toggle("rt-picked", !!place);
    for (const option of placeButtons)
      option.setAttribute("aria-pressed", String(option.value === place));
    const selected =
      series.length === 1
        ? series[0].replace(/^World Marathon |^SuperHalfs /, "")
        : series.length + " series";
    seriesButton.querySelector("span").textContent = series.length ? selected : "All series";
    if (series.length > 1) seriesButton.setAttribute("aria-label", selected + ": " + series.join(", "));
    else if (series.length) seriesButton.setAttribute("aria-label", "Series: " + series[0]);
    else seriesButton.removeAttribute("aria-label");
    seriesButton.classList.toggle("rt-picked", series.length > 0);
    allSeries.setAttribute("aria-pressed", String(!series.length));
    checks.forEach((c) => (c.checked = series.includes(c.value)));
    openOnly.checked = state.openOnly;
    statusButton.querySelector("span").textContent = state.openOnly ? "Open" : "Registration";
    statusButton.classList.toggle("rt-picked", state.openOnly);
    if (state.openOnly) statusButton.setAttribute("aria-label", "Registration: Open");
    else statusButton.removeAttribute("aria-label");
    clear.hidden = !(series.length || region || nation || state.openOnly);
    return races.filter(
      (r) =>
        (!state.openOnly || r.status === "open") &&
        (!series.length || series.includes(r.series)) &&
        (!region || countries.includes(r.country)) &&
        (!nation || nation === r.country),
    );
  }
  function render() {
    const { field, dir } = state;
    const ordered = applyFilters().sort((a, b) => {
      // Undated races belong below the calendar in either direction.
      if (field === "date" && (a.startTime === null || b.startTime === null)) {
        return Number(a.startTime === null) - Number(b.startTime === null) || byRecent(a, b);
      }
      return dir * compare[field](a, b) || (field === "status" ? byDue(a, b) : 0) || byRecent(a, b);
    });
    root.querySelector(".rt-size").textContent =
      ordered.length + (ordered.length === 1 ? " race" : " races");
    root.querySelector(".rt-empty").hidden = ordered.length > 0;
    if (state.open && !ordered.some((p) => p.id === state.open)) state.open = null;
    const fragment = document.createDocumentFragment();
    for (const p of ordered) fragment.append(...rows.get(p.id));
    body.replaceChildren(fragment);
    for (const button of buttons) {
      const active = button.dataset.sort === field;
      button.classList.toggle("rt-active", active);
      button.querySelectorAll("svg").forEach((el) => el.remove());
      button.append(makeIcon(active ? (dir === 1 ? "arrow-up" : "arrow-down") : "arrow-up-down"));
    }
    root.querySelectorAll("th[aria-sort]").forEach((th) => th.removeAttribute("aria-sort"));
    buttons
      .find((b) => b.dataset.sort === field)
      ?.closest("th")
      .setAttribute("aria-sort", dir === 1 ? "ascending" : "descending");
    expand(state.open);
    root.querySelector(".rt-mode").hidden = field !== "recent";
    restore.hidden = field === "recent";
    root.querySelector(".rt-narration").textContent =
      named[field] + (field === "recent" ? "" : dir === 1 ? " ascending" : " descending");
  }
  function update(patch) {
    state = { ...state, ...patch, open: null };
    const previousOffset = view.scrollTop;
    render();
    view.scrollTop = Math.min(previousOffset, root.querySelector(".rt-mast").offsetHeight);
  }
  function sort(field) {
    update({ field, dir: field !== "recent" && state.field === field ? -state.dir : 1 });
  }
  clear.addEventListener("click", () => {
    update(defaultFilters);
    locationButton.focus({ preventScroll: true });
  });
  buttons.forEach((b) => b.addEventListener("click", () => sort(b.dataset.sort)));
  restore.addEventListener("click", () => {
    const last = buttons.find((b) => b.dataset.sort === state.field);
    sort("recent");
    last?.focus({ preventScroll: true });
  });

  const measure = () =>
    document.documentElement.style.setProperty("--rt-top-h", topBar.offsetHeight + "px");
  new ResizeObserver(measure).observe(topBar);
  measure();

  let lastFeed,
    loading = false;
  async function refresh() {
    if (loading || document.hidden) return;
    loading = true;
    try {
      const response = await fetch("races.json", {
        cache: "no-cache",
        signal: AbortSignal.timeout(15000),
      });
      if (!response.ok) throw new Error("Race list unavailable");
      const text = await response.text();
      if (text === lastFeed) return;
      const data = JSON.parse(text);
      if (!Array.isArray(data)) throw new Error("Invalid race list");
      const focused = document.activeElement.closest(".rt-main")?.dataset.id;
      races = data.map((race, order) => ({
        ...race,
        order,
        // The feed contains ISO calendar dates. Sort ranges by their first day in UTC.
        startTime: race.dates.length ? day(race.dates[0]).getTime() : null,
      }));
      rows.clear();
      races.forEach(makeRow);
      populateFilters();
      render();
      highlightUpdates();
      if (focused) rows.get(focused)?.[0].querySelector(".rt-name").focus({ preventScroll: true });
      lastFeed = text;
    } catch (error) {
      if (!lastFeed) root.querySelector(".rt-size").textContent = "Could not load races. Retrying…";
      console.warn("Race list refresh failed", error);
    } finally {
      loading = false;
    }
  }
  refresh();
  document.addEventListener("visibilitychange", refresh);
  setInterval(refresh, 30000);
})();
