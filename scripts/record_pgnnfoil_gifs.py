#!/usr/bin/env python3
"""Record webapp PGNNfoil Rollout & Hybrid mode as screen-recording GIFs."""
from playwright.sync_api import sync_playwright
import os, base64, time, requests
from PIL import Image
import io

OUT = "/home/air/cfddata/results/thesis_figures/screenshots"
os.makedirs(OUT, exist_ok=True)
BASE = "http://localhost:8000"
PROXIES = {"http": None, "https": None}


def cdp_frame(page):
    """Capture one frame via CDP, return PIL Image."""
    client = page.context.new_cdp_session(page)
    result = client.send("Page.captureScreenshot", {
        "format": "png", "captureBeyondViewport": False
    })
    client.detach()
    return Image.open(io.BytesIO(base64.b64decode(result["data"])))


def trigger_and_wait(mode, case_idx=2, num_steps=29, correction=0):
    """Trigger rollout via REST API and wait for completion."""
    body = {
        "case_idx": case_idx,
        "num_steps": num_steps,
        "correction_interval": correction,
        "mode": mode,
    }
    r = requests.post(f"{BASE}/api/pgnnfoil/rollout", json=body, proxies=PROXIES)
    job_id = r.json().get("job_id")
    print(f"  Job {job_id} submitted...")

    for _ in range(180):  # max 3 min
        time.sleep(1)
        r = requests.get(f"{BASE}/api/jobs/{job_id}", proxies=PROXIES)
        info = r.json()
        if info.get("status") == "completed":
            print(f"  Job completed: {info.get('message', '')}")
            return job_id, info
        if info.get("status") == "failed":
            print(f"  Job FAILED: {info.get('message', '')}")
            return job_id, info
    print("  Timeout waiting for job!")
    return job_id, None


def record_mode(page, mode_name, pgnn_mode_val, gif_name, correction_val=0):
    """Navigate, set params, show pre-computed results, record as GIF."""
    frames = []

    # Navigate to Physical Model — force fresh page
    page.goto(BASE + "?_t=" + str(int(time.time())))
    page.wait_for_load_state("networkidle")
    page.wait_for_timeout(2000)
    page.locator(".main-nav button").nth(2).click()
    page.wait_for_timeout(1500)

    # Select PGNNfoil
    page.select_option("#model-type", "pgnnfoil")
    page.wait_for_timeout(800)

    # Select amplitude 4° (case_idx=2)
    page.select_option("#pgnn-amplitude", "2")
    page.wait_for_timeout(300)

    # Select mode
    page.select_option("#pgnn-mode", pgnn_mode_val)
    page.wait_for_timeout(500)

    # Set params
    page.fill("#pgnn-steps", "29")
    if pgnn_mode_val == "hybrid":
        page.fill("#pgnn-correction", str(correction_val))
    page.wait_for_timeout(500)

    # Frame: parameter setup
    frames.append(cdp_frame(page))
    print(f"  Frame 1: parameter setup")

    # Remove any existing results visibility
    page.evaluate("document.getElementById('model-resultsSection')?.classList.remove('visible')")

    # Click Run
    page.locator("#model-runBtn").click()
    page.wait_for_timeout(2000)

    # Frame: running
    frames.append(cdp_frame(page))
    print(f"  Frame 2: running...")

    # Wait for results — check status bar text for completion
    max_wait = 180
    start = time.time()
    while time.time() - start < max_wait:
        status_text = page.locator("#model-statusBar").text_content() or ""
        if "MSE" in status_text or "Error" in status_text:
            break
        page.wait_for_timeout(2000)

    page.wait_for_timeout(3000)

    # Scroll down to show results
    page.evaluate("window.scrollTo(0, 80)")
    page.wait_for_timeout(500)

    # Capture result frames (the webapp displays an animated GIF in the image)
    for i in range(15):
        frames.append(cdp_frame(page))
        print(f"  Frame {3+i}: result t={i}")
        page.wait_for_timeout(500)

    # Save GIF
    if len(frames) >= 3:
        # First 2 frames (setup, running) show longer; result frames cycle fast
        durations = [2000, 1500] + [400] * (len(frames) - 2)
        durations[-1] = 2000  # last frame lingers

        gif_path = f"{OUT}/{gif_name}"
        frames[0].save(
            gif_path,
            save_all=True,
            append_images=frames[1:],
            duration=durations[:len(frames)],
            loop=0,
        )
        size_kb = os.path.getsize(gif_path) // 1024
        print(f"  Saved: {gif_name} ({len(frames)} frames, {size_kb} KB)")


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
    page.set_default_timeout(60000)

    # ===== 1. Rollout mode =====
    print("\n[1/2] PGNNfoil Rollout mode...")
    record_mode(page, "Rollout", "rollout", "fig5-15_pgnnfoil_rollout_webapp.gif")

    # ===== 2. Hybrid mode =====
    print("\n[2/2] PGNNfoil Hybrid mode...")
    record_mode(page, "Hybrid", "hybrid", "fig5-16_pgnnfoil_hybrid_webapp.gif", correction_val=5)

    browser.close()

print("\nDone!")
for f in ["fig5-15_pgnnfoil_rollout_webapp.gif", "fig5-16_pgnnfoil_hybrid_webapp.gif"]:
    path = f"{OUT}/{f}"
    if os.path.exists(path):
        img = Image.open(path)
        print(f"  {f}: {img.size[0]}x{img.size[1]}px, {os.path.getsize(path)//1024}KB")
