import os, time, requests
MODEL = "deepseek-flash"

def chat(text, images_b64, retries=3):
    """One chat call with PNG images; returns the answer text. Key comes from the DEEP_SEEK_API_KEY env var."""
    content = [{"type": "text", "text": text}] + [{"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b}"}} for b in images_b64]
    body = {"model": MODEL, "max_tokens": 14000, "temperature": 0, "messages": [{"role": "user", "content": content}]}
    for i in range(retries):
        r = requests.post("https://api.deepseek.com/chat/completions", headers={"Authorization": "Bearer " + os.environ["DEEP_SEEK_API_KEY"]}, json=body, timeout=300)
        if r.status_code == 200 and r.json()["choices"][0]["message"].get("content"):
            return r.json()["choices"][0]["message"]["content"]
        time.sleep(3 * (i + 1))
    raise RuntimeError(f"HTTP {r.status_code}: {r.text[:200]}")
