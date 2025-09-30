import qrcode

def make(text, fname, box_size=12, border=2):
    qr = qrcode.QRCode(version=None, box_size=box_size, border=border)
    qr.add_data(text)
    qr.make(fit=True)
    img = qr.make_image(fill_color="black", back_color="white")
    img.save(fname)

for label in ["BTN_1", "BTN_2", "BTN_3"]:
    make(label, f"qr_{label}.png")

print("Saved qr_BTN_1.png, qr_BTN_2.png, qr_BTN_3.png")
