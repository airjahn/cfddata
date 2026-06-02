#!/usr/bin/env python3
"""Take 4 thesis figures with actual results using real Chrome + CDP."""
from playwright.sync_api import sync_playwright
import os, base64

OUT = "/home/air/cfddata/results/thesis_figures/screenshots"
os.makedirs(OUT, exist_ok=True)
BASE = "http://localhost:8000"

with sync_playwright() as p:
    browser = p.chromium.launch(
        headless=False,
        args=['--font-render-hinting=none']
    )
    context = browser.new_context(
        viewport={"width": 1400, "height": 900},
        device_scale_factor=2,
    )
    page = context.new_page()
    page.set_default_timeout(15000)

    def cdp_shot(name):
        client = page.context.new_cdp_session(page)
        result = client.send("Page.captureScreenshot", {"format": "png", "captureBeyondViewport": False})
        with open(f"{OUT}/{name}", "wb") as f:
            f.write(base64.b64decode(result["data"]))
        client.detach()
        print(f"  Saved: {name}")

    def nav(idx):
        page.locator(".main-nav button").nth(idx).click()
        page.wait_for_timeout(1500)

    # ==================================================
    # 图4-7: Simulation — 带Cp结果的仿真浏览页面
    # ==================================================
    page.goto(BASE)
    page.wait_for_load_state("networkidle")
    page.wait_for_timeout(2000)
    # Switch to browse sub-page
    page.locator(".sub-tab").nth(1).click()
    page.wait_for_timeout(1000)
    page.select_option("#browse-airfoil", "naca4412")
    page.wait_for_timeout(2000)
    # Click a condition to show results
    cond = page.locator(".condition-item-card")
    if cond.count() > 0:
        cond.first.click()
        page.wait_for_timeout(3000)
    cdp_shot("fig4-7.png")
    print("图4-7: CFD仿真模块(带结果) ✓")

    # ==================================================
    # 图4-8: Physical Model — DeepONet + CFD参考线
    # ==================================================
    nav(2)
    page.select_option("#model-airfoil", "naca4412")
    page.select_option("#model-type", "deeponet")
    page.fill("#model-aoa", "4.0")
    page.locator("#model-runBtn").click()
    page.wait_for_timeout(12000)
    cdp_shot("fig4-8.png")
    print("图4-8: DeepONet预测(带CFD参考) ✓")

    # ==================================================
    # 图4-9: DA — 运行同化并展示结果
    # ==================================================
    nav(3)
    page.select_option("#da-airfoil", "naca4412")
    page.wait_for_timeout(500)
    # Run assimilation
    try:
        page.locator("button:has-text('运行同化')").first.click()
        page.wait_for_timeout(15000)
    except:
        try:
            page.locator("#da-runBtn").click()
            page.wait_for_timeout(15000)
        except:
            # Try any run button on the page
            buttons = page.locator("button.action-btn, button.btn-primary")
            for i in range(buttons.count()):
                txt = buttons.nth(i).text_content()
                if "同化" in txt or "Run" in txt:
                    buttons.nth(i).click()
                    page.wait_for_timeout(15000)
                    break
    cdp_shot("fig4-9.png")
    print("图4-9: 数据同化结果 ✓")

    # ==================================================
    # 图4-10: Real Data — 实验Cp曲线 或 观测浏览
    # ==================================================
    nav(1)
    # Try to load experimental data
    try:
        page.select_option("#real-airfoil", "naca4412")
        page.wait_for_timeout(2000)
        case_sel = page.locator("#real-case")
        options = case_sel.locator("option").all()
        if len(options) > 1:
            case_sel.select_option(index=1)
            page.wait_for_timeout(3000)
    except:
        pass

    # If no experiment loaded, switch to browse observations
    try:
        placeholder = page.locator("#real-resultsPlaceholder")
        if placeholder.is_visible():
            # No experiment data, show observations instead
            page.locator("#page-realdata .sub-nav button").nth(2).click()
            page.wait_for_timeout(800)
            page.locator("text=刷新列表").click()
            page.wait_for_timeout(2000)
            obs = page.locator(".obs-item")
            if obs.count() > 0:
                obs.first.click()
                page.wait_for_timeout(1500)
    except:
        pass

    cdp_shot("fig4-10.png")
    print("图4-10: 实验/观测数据浏览 ✓")

    browser.close()

print(f"\n完成! 论文截图:")
for name in ["fig4-7.png", "fig4-8.png", "fig4-9.png", "fig4-10.png"]:
    path = f"{OUT}/{name}"
    if os.path.exists(path):
        from PIL import Image
        img = Image.open(path)
        print(f"  {name}: {img.size[0]}x{img.size[1]}px ({os.path.getsize(path)//1024}KB)")
