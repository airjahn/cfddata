#!/usr/bin/env python3
"""Take missing screenshots using real Chrome + CDP."""
from playwright.sync_api import sync_playwright
import os, base64, subprocess

OUT = "/home/air/cfddata/results/thesis_figures/screenshots"
BASE = "http://localhost:8000"

with sync_playwright() as p:
    browser = p.chromium.launch(headless=False, args=['--font-render-hinting=none'])
    context = browser.new_context(viewport={"width": 1400, "height": 900}, device_scale_factor=2)
    page = context.new_page()
    page.set_default_timeout(12000)

    def cdp_shot(name):
        client = page.context.new_cdp_session(page)
        result = client.send("Page.captureScreenshot", {"format": "png", "captureBeyondViewport": False})
        with open(f"{OUT}/{name}", "wb") as f:
            f.write(base64.b64decode(result["data"]))
        client.detach()
        print(f"  Saved: {name}")

    # ===== PGNNfoil Fast mode =====
    page.goto(BASE)
    page.wait_for_load_state("networkidle")
    page.wait_for_timeout(2000)
    page.locator(".main-nav button").nth(2).click()
    page.wait_for_timeout(1500)
    page.select_option("#model-airfoil", "naca0012")
    page.select_option("#model-type", "pgnnfoil")
    page.wait_for_timeout(800)
    page.select_option("#pgnn-mode", "fast")
    page.wait_for_timeout(300)
    cdp_shot("pgnnfoil_mode_fast.png")

    # ===== PGNNfoil Rollout mode =====
    page.select_option("#pgnn-mode", "rollout")
    page.wait_for_timeout(500)
    cdp_shot("pgnnfoil_mode_rollout.png")

    # ===== PGNNfoil Hybrid mode =====
    page.select_option("#pgnn-mode", "hybrid")
    page.wait_for_timeout(500)
    cdp_shot("pgnnfoil_mode_hybrid.png")

    # ===== WebSocket with data =====
    page.locator(".main-nav button").nth(1).click()
    page.wait_for_timeout(1000)
    page.locator("#page-realdata .sub-nav button").nth(3).click()
    page.wait_for_timeout(800)
    page.locator("#ws-connect-btn").click()
    page.wait_for_timeout(2000)

    # Send mock data via REST (mock_sensor uses REST by default, no WS needed for screenshot)
    mock = subprocess.Popen(
        ["python", "scripts/mock_sensor.py", "--airfoil", "naca4412,naca0012", "--n-sensors", "15"],
        cwd="/home/air/cfddata", stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    mock.wait(timeout=15)
    page.wait_for_timeout(3000)
    cdp_shot("ws_realtime_with_data.png")

    browser.close()

print("\nDone!")
for f in ["pgnnfoil_mode_fast.png","pgnnfoil_mode_rollout.png","pgnnfoil_mode_hybrid.png","ws_realtime_with_data.png"]:
    path = f"{OUT}/{f}"
    if os.path.exists(path):
        from PIL import Image
        img = Image.open(path)
        print(f"  {f}: {img.size[0]}x{img.size[1]}px ({os.path.getsize(path)//1024}KB)")
