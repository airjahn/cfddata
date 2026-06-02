#!/usr/bin/env python3
"""Take screenshots using real Chrome window via CDP screenshot command."""
from playwright.sync_api import sync_playwright
import os

OUT = "/home/air/cfddata/results/thesis_figures/screenshots"
os.makedirs(OUT, exist_ok=True)
BASE = "http://localhost:8000"

with sync_playwright() as p:
    # Launch real Chromium with GUI (not headless)
    browser = p.chromium.launch(
        headless=False,
        args=['--force-device-scale-factor=1.5', '--font-render-hinting=none']
    )
    context = browser.new_context(
        viewport={"width": 1400, "height": 900},
        device_scale_factor=2,
    )
    page = context.new_page()
    page.set_default_timeout(12000)

    def cdp_screenshot(name, msg):
        """Use Chrome DevTools Protocol for screenshot."""
        client = page.context.new_cdp_session(page)
        result = client.send("Page.captureScreenshot", {
            "format": "png",
            "quality": 100,
            "captureBeyondViewport": False,
        })
        import base64
        with open(f"{OUT}/{name}", "wb") as f:
            f.write(base64.b64decode(result["data"]))
        client.detach()
        print(f"  {msg}")

    def nav(idx):
        page.locator(".main-nav button").nth(idx).click()
        page.wait_for_timeout(1500)

    # ===== 1. Simulation =====
    page.goto(BASE)
    page.wait_for_load_state("networkidle")
    page.wait_for_timeout(2000)
    cdp_screenshot("01_sim_module.png", "1. CFD仿真模块")

    page.select_option("#sim-airfoil", "naca4412")
    page.fill("#sim-aoa", "4.0"); page.fill("#sim-re", "3000000"); page.fill("#sim-ma", "0.5")
    page.wait_for_timeout(500)
    cdp_screenshot("02_sim_params.png", "2. 仿真参数")

    page.locator(".sub-tab").nth(1).click()
    page.wait_for_timeout(1000)
    try:
        page.select_option("#browse-airfoil", "naca4412")
        page.wait_for_timeout(2000)
        cond = page.locator(".condition-item-card")
        if cond.count() > 0:
            cond.first.click()
            page.wait_for_timeout(2000)
    except: pass
    cdp_screenshot("03_sim_browse.png", "3. 仿真结果浏览")

    # ===== Physical Model =====
    nav(2)
    page.select_option("#model-airfoil", "naca4412")
    page.select_option("#model-type", "deeponet")
    page.fill("#model-aoa", "4.0")
    page.locator("#model-runBtn").click()
    page.wait_for_timeout(12000)
    cdp_screenshot("04_deeponet_cp.png", "4. DeepONet Cp")

    try:
        page.locator("#page-model .tab").nth(1).click()
        page.wait_for_timeout(2000)
        cdp_screenshot("05_deeponet_field.png", "5. DeepONet压力场")
    except: pass

    page.locator("#page-model .tab").nth(0).click()
    page.wait_for_timeout(500)
    page.select_option("#model-type", "panel")
    page.locator("#model-runBtn").click()
    page.wait_for_timeout(10000)
    cdp_screenshot("06_panel_result.png", "6. 面板法结果")

    page.select_option("#model-type", "pgnnfoil")
    page.wait_for_timeout(800)
    cdp_screenshot("07_pgnnfoil_params.png", "7. PGNNfoil")

    # ===== Real Data =====
    nav(1)
    cdp_screenshot("08_realdata_exp.png", "8. 实验数据")

    page.locator("#page-realdata .sub-nav button").nth(1).click()
    page.wait_for_timeout(1000)
    page.select_option("#obs-upload-airfoil", "naca4412")
    page.fill("#obs-paste-data", "0.05,-0.82\n0.10,-1.21\n0.15,-1.05\n0.20,-0.93\n0.30,-0.72\n0.40,-0.55\n0.50,-0.38\n0.60,-0.22\n0.70,-0.12\n0.80,-0.03\n0.90,0.04\n0.95,0.07")
    page.wait_for_timeout(500)
    cdp_screenshot("09_upload_obs.png", "9. 上传观测")

    page.locator("#page-realdata .sub-nav button").nth(2).click()
    page.wait_for_timeout(800)
    page.locator("text=刷新列表").click()
    page.wait_for_timeout(2000)
    try:
        obs = page.locator(".obs-item")
        if obs.count() > 0:
            obs.first.click()
            page.wait_for_timeout(1500)
    except: pass
    cdp_screenshot("10_browse_obs.png", "10. 浏览观测")

    page.locator("#page-realdata .sub-nav button").nth(3).click()
    page.wait_for_timeout(800)
    cdp_screenshot("11_realtime_monitor.png", "11. 实时监控")

    # ===== DA =====
    nav(3)
    try: page.select_option("#da-airfoil", "naca4412")
    except: pass
    page.wait_for_timeout(800)
    cdp_screenshot("12_da_module.png", "12. 数据同化")

    browser.close()

print(f"\nDone!")
for f in sorted(os.listdir(OUT)):
    if f[0].isdigit():
        from PIL import Image
        img = Image.open(f"{OUT}/{f}")
        print(f"  {f}: {img.size[0]}x{img.size[1]}px ({os.path.getsize(f'{OUT}/{f}')//1024}KB)")
