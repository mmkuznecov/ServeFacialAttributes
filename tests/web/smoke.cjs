const { chromium } = require("playwright");
const assert = require("node:assert/strict");
(async () => {
  const browser = await chromium.launch({
    channel: process.env.CHROME_CHANNEL || "chrome",
    headless: true,
  });
  const page = await browser.newPage({
    viewport: { width: 1366, height: 950 },
    permissions: ["clipboard-read", "clipboard-write"],
  });
  try {
    page.setDefaultTimeout(30000);
    const errors = [];
    page.on("pageerror", (e) => errors.push(e.message));
    page.on("console", (m) => {
      if (m.type() === "error") errors.push(m.text());
    });
    const check = async (n, fn) => {
      const res = page.waitForResponse((r) => r.url().includes("/v1/analyze"));
      await fn();
      assert.equal((await res).status(), 200);
      await page.waitForFunction(
        (n) =>
          document.querySelector("#count").innerText === String(n) &&
          !document.querySelector("#count").hidden,
        n,
      );
      assert.equal(await page.locator(".frame").count(), n);
      assert.equal(await page.locator(".dot").count(), n * 5);
    };
    await check(1, () => page.goto("http://127.0.0.1:8000"));
    for (const [id, n] of [
      [2, 1],
      [4, 1],
      [5, 0],
      [3, 3],
    ])
      await check(n, () => page.click("#gallery button:nth-child(" + id + ")"));
    await page.click('.frame[aria-label="Лицо 2"]');
    assert.equal(await page.inputValue("#choose"), "1");
    await page.selectOption("#choose", "2");
    assert.equal(await page.locator(".frame.active").getAttribute("aria-label"), "Лицо 3");
    await page.click("#boxes");
    assert.equal(await page.locator(".frame").count(), 0);
    await page.click("#points");
    assert.equal(await page.locator(".dot").count(), 0);
    await page.click("#boxes");
    await page.click("#points");
    await page.click("#expand");
    await page.waitForSelector("#stage.full");
    await page.keyboard.press("Escape");
    await page.click(".coords summary");
    await page.waitForSelector(".coords[open]");
    await page.selectOption("#profile", "custom");
    await page.fill("#limit", "1");
    await check(1, () => page.click("#settings .primary"));
    await page.selectOption("#profile", "edit");
    await page.click("#cancel");
    await check(1, () => page.setInputFiles("#file", "tests/test_images/bald.jpg"));
    if (await page.locator('#profile option[value="pose_age"]').isEnabled()) {
      await check(1, () => page.selectOption("#profile", "pose_age"));
      assert.equal(await page.locator("#result .warning").count(), 0);
      assert.ok((await page.innerText("#result")).includes("Оценка, лет"));
      assert.ok((await page.innerText("#result")).includes("Поворот, °"));
    }
    await check(1, () => page.selectOption("#profile", "skin"));
    assert.equal(await page.locator("#result .warning").count(), 0);
    assert.ok((await page.innerText("#result")).includes("Цвет кожи"));
    await page.setInputFiles("#file", {
      name: "bad.png",
      mimeType: "image/png",
      buffer: Buffer.from("bad"),
    });
    await page.waitForSelector("#notice:visible");
    await check(1, () => page.click("#gallery button:first-child"));
    await page.click("#json");
    const result = JSON.parse(await page.innerText("#payload"));
    assert.equal(result.face_count, 1);
    assert.deepEqual(result.faces[0].errors, {});
    assert.ok(result.faces[0].results.apparent_skincolor.usable_pixels > 0);
    await page.click("#copy");
    await page.waitForFunction(() => document.querySelector("#copy").innerText === "Скопировано");
    await page.click("#close");
    const file = page.waitForEvent("download");
    await page.click("#save");
    assert.equal((await file).suggestedFilename(), "analysis.json");
    for (const width of [1280, 390, 320]) {
      await page.setViewportSize({ width, height: 900 });
      for (const name of ["resources", "models", "analysis"]) {
        await page.click('nav a[href="#' + name + '"]');
        await page.waitForSelector("#" + name + ":visible");
        if (name === "resources") await page.waitForSelector("#details div");
        if (name === "models") await page.waitForSelector("#catalog tr");
        const actual = await page.evaluate(() => document.body.scrollWidth);
        assert.equal(actual, width);
      }
    }
    await page.click('nav a[href="#resources"]');
    await page.click("#metrics");
    await page.waitForSelector("#raw[open]");
    assert.ok((await page.innerText("#payload")).includes("face_process_cpu_percent"));
    assert.deepEqual(errors, []);
    console.log("Browser checks passed");
  } catch (e) {
    console.log(e);
    process.exitCode = 1;
  } finally {
    await browser.close();
  }
})();
