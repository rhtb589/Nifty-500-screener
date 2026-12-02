import io

p = "templates/quant.html"
src = io.open(p, encoding="utf-8").read()

# 1. Remove the integrated stat-arb <section>
start = src.index('  <section class="q-card" id="statArbSection">')
end = src.index('  <section class="q-card q-insights">')
removed_html = src[start:end]
src = src[:start] + src[end:]

# 2. Remove the stat-arb JS block (from the section comment to the boot comment)
js_start = src.index("/* ---------------- statistical arbitrage ---------------- */")
js_end = src.index("/* ---------------- boot ---------------- */")
src = src[:js_start] + src[js_end:]

# 3. Remove the loadStatArb() call in load()
src = src.replace(
    "    renderCharts();\n"
    "    // Stat-arb is a heavier scan — kick it off after the main dashboard is up.\n"
    "    loadStatArb();\n",
    "    renderCharts();\n",
)

io.open(p, "w", encoding="utf-8", newline="").write(src)
print("html block removed:", len(removed_html), "chars; js block removed:", js_end - js_start, "chars")
