import io, base64
from PIL import Image, ImageDraw

PROMPT_SIDE = """This image shows the same 3 km x 3 km area in British Columbia at two dates, side by side: LEFT = {y0} (earlier), RIGHT = {y1} (later). Landsat true colour, 30 m pixels. Black = missing data.

Compare the two panels carefully. Forest appears dark green; cleared forest (clearcut), burn scars and landslides appear as pale tan, pink, grey or light-green patches, often with straight edges or roads. Ignore haze, seasonal colour shifts, shadows, and river-channel shifts.

Return only JSON, filling "changes_seen" first:
{{"changes_seen": "list every new pale/cleared patch in the right panel that is dark forest in the left panel, or say none",
 "forest_loss": true | false,
 "type": "clearcut" | "fire" | "landslide" | "other" | "none",
 "confidence": 0.0 to 1.0,
 "loss_fraction_of_tile": 0.0 to 1.0}}"""

def side_image(p0, p1, y0, y1):
    ims = []
    for p in (p0, p1):
        im = Image.open(p).convert("RGBA"); bg = Image.new("RGBA", im.size, (0, 0, 0, 255)); bg.alpha_composite(im)
        ims.append(bg.convert("RGB").point([round(255 * (i / 255) ** 0.6) for i in range(256)] * 3).resize((512, 512), Image.BICUBIC))
    c = Image.new("RGB", (1034, 512), (255, 255, 255)); c.paste(ims[0], (0, 0)); c.paste(ims[1], (522, 0))
    ImageDraw.Draw(c).text((6, 4), str(y0), fill=(255, 255, 0)); ImageDraw.Draw(c).text((528, 4), str(y1), fill=(255, 255, 0))
    buf = io.BytesIO(); c.save(buf, format="PNG"); return base64.b64encode(buf.getvalue()).decode()

PROMPT = """You are shown two satellite tiles of the same 3 km x 3 km area in British Columbia (Landsat true colour, 30 m pixels, north up). Image 1 is the EARLIER date, Image 2 is the LATER date. Black areas are missing data, not water.

Decide whether forest was destroyed or removed between Image 1 and Image 2 (clearcut logging, wildfire/burn scar, landslide). Ignore seasonal colour differences, haze, shadows and river-channel shifts.

Return only JSON:
{"forest_loss": true | false,
 "type": "clearcut" | "fire" | "landslide" | "other" | "none",
 "confidence": 0.0 to 1.0,
 "loss_fraction_of_tile": 0.0 to 1.0,
 "evidence": "one short sentence"}"""
