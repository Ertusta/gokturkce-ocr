from PIL import Image, ImageDraw, ImageFont
import os

old_turkic_chars = [
    '\U00010C00', '\U00010C01', '\U00010C02', '\U00010C03',
    '\U00010C04', '\U00010C05', '\U00010C06', '\U00010C07',
    '\U00010C08', '\U00010C09', '\U00010C0A', '\U00010C0B',
    '\U00010C0C', '\U00010C0D', '\U00010C0E', '\U00010C0F',
    '\U00010C10', '\U00010C11', '\U00010C12', '\U00010C13',
    '\U00010C14', '\U00010C15', '\U00010C16', '\U00010C17',
    '\U00010C18', '\U00010C19', '\U00010C1A', '\U00010C1B',
    '\U00010C1C', '\U00010C1D', '\U00010C1E', '\U00010C1F',

    '\U00010C20', '\U00010C21', '\U00010C22', '\U00010C23',
    '\U00010C24', '\U00010C25', '\U00010C26', '\U00010C27',
    '\U00010C28', '\U00010C29', '\U00010C2A', '\U00010C2B',
    '\U00010C2C', '\U00010C2D', '\U00010C2E', '\U00010C2F',

    '\U00010C30', '\U00010C31', '\U00010C32', '\U00010C33',
    '\U00010C34', '\U00010C35', '\U00010C36', '\U00010C37',
    '\U00010C38', '\U00010C39', '\U00010C3A', '\U00010C3B',
    '\U00010C3C', '\U00010C3D', '\U00010C3E', '\U00010C3F',

    '\U00010C40', '\U00010C41', '\U00010C42', '\U00010C43',
    '\U00010C44', '\U00010C45', '\U00010C46', '\U00010C47',
    '\U00010C48', '\U00010C49', '\U00010C4A', '\U00010C4B',
    '\U00010C4C', '\U00010C4D', '\U00010C4E', '\U00010C4F'
]


font_folder = "fonts/"
output_folder = "dataset/"
W, H = 256, 256

for font_file in os.listdir(font_folder):
    if font_file.endswith(".ttf") or font_file.endswith(".otf"):
        font_path = os.path.join(font_folder, font_file)
        try:
            font = ImageFont.truetype(font_path, 180)
        except:
            continue

        for char in old_turkic_chars:
            label = f"U{ord(char):05X}"
            char_folder = os.path.join(output_folder, label)
            os.makedirs(char_folder, exist_ok=True)

            img = Image.new("RGB", (W, H), "white")
            draw = ImageDraw.Draw(img)

            # Metni ortalamak için textbbox kullanıyoruz
            bbox = draw.textbbox((0, 0), char, font=font)
            w, h = bbox[2] - bbox[0], bbox[3] - bbox[1]

            draw.text(((W - w) / 2, (H - h) / 2), char, font=font, fill="black")

            filename = f"{font_file[:-4]}.png"
            img.save(os.path.join(char_folder, filename))
