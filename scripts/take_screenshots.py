#!/usr/bin/env python3
"""Take thesis screenshots - HiDPI with correct fonts."""
from playwright.sync_api import sync_playwright
import os

OUT = "/home/air/cfddata/results/thesis_figures/screenshots"
os.makedirs(OUT, exist_ok=True)
BASE = "http://localhost:8000"

with sync_playwright() as p:
    browser = p.chromium.launch(headless=True)
    # 2x device scale factor for crisp text
    page = browser.new_page(
        viewport={"width": 1400, "height": 900},
        device_scale_factor=2
    )
    page.set_default_timeout(10000)

    def shot(name, msg):
        page.screenshot(path=f"{OUT}/{name}")
        print(f"  {msg}")

    def nav(idx):
        page.locator(".main-nav button").nth(idx).click()
        page.wait_for_timeout(1500)

    # ===== 1. Simulation =====
    page.goto(BASE)
    page.wait_for_load_state("networkidle")
    page.wait_for_timeout(2000)
    shot("01_sim_module.png", "1. CFD仿真模块首页")

    page.select_option("#sim-airfoil", "naca4412")
    page.fill("#sim-aoa", "4.0"); page.fill("#sim-re", "3000000"); page.fill("#sim-ma", "0.5")
    page.wait_for_timeout(500)
    shot("02_sim_params.png", "2. 仿真参数配置")

    # Browse results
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
    shot("03_sim_browse.png", "3. CFD仿真结果浏览(带Cp曲线)")

    # ===== 4-6. Physical Model =====
    nav(2)
    page.select_option("#model-airfoil", "naca4412")
    page.select_option("#model-type", "deeponet")
    page.fill("#model-aoa", "4.0")
    page.locator("#model-runBtn").click()
    page.wait_for_timeout(12000)
    shot("04_deeponet_cp.png", "4. DeepONet Cp预测结果")

    try:
        page.locator("#page-model .tab").nth(1).click()
        page.wait_for_timeout(2000)
        shot("05_deeponet_field.png", "5. DeepONet压力场")
    except: pass

    page.locator("#page-model .tab").nth(0).click()
    page.wait_for_timeout(500)
    page.select_option("#model-type", "panel")
    page.locator("#model-runBtn").click()
    page.wait_for_timeout(10000)
    shot("06_panel_result.png", "6. 面板法预测结果")

    page.select_option("#model-type", "pgnnfoil")
    page.wait_for_timeout(800)
    shot("07_pgnnfoil_params.png", "7. PGNNfoil参数面板")

    # ===== 8-11. Real Data =====
    nav(1)
    shot("08_realdata_exp.png", "8. 实验数据浏览")

    page.locator("#page-realdata .sub-nav button").nth(1).click()
    page.wait_for_timeout(1000)
    page.select_option("#obs-upload-airfoil", "naca4412")
    page.fill("#obs-paste-data", "0.05,-0.82\n0.10,-1.21\n0.15,-1.05\n0.20,-0.93\n0.30,-0.72\n0.40,-0.55\n0.50,-0.38\n0.60,-0.22\n0.70,-0.12\n0.80,-0.03\n0.90,0.04\n0.95,0.07")
    page.wait_for_timeout(500)
    shot("09_upload_obs.png", "9. 观测数据上传")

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
    shot("10_browse_obs.png", "10. 观测记录浏览(含Cp曲线)")

    page.locator("#page-realdata .sub-nav button").nth(3).click()
    page.wait_for_timeout(800)
    shot("11_realtime_monitor.png", "11. 实时传感器监控")

    # ===== 12. Data Assimilation =====
    nav(3)
    try:
        page.select_option("#da-airfoil", "naca4412")
    except: pass
    page.wait_for_timeout(800)
    shot("12_da_module.png", "12. 数据同化模块")

    browser.close()

print(f"\nDone! {len([f for f in os.listdir(OUT) if f.startswith(('0','1'))])} screenshots")
for f in sorted(os.listdir(OUT)):
    if not f[0].isdigit(): continue
    from PIL import Image
    img = Image.open(f"{OUT}/{f}")
    print(f"  {f}: {img.size[0]}x{img.size[1]}px ({os.path.getsize(f'{OUT}/{f}')//1024}KB)")
