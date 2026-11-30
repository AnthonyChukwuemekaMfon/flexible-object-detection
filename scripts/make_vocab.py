"""Builds data/vocab.txt: the word list for the custom-vocabulary model (LVIS + Objects365 + our own everyday words)."""
import re, sys
from pathlib import Path
from ultralytics.utils import YAML
import ultralytics

cfg = Path(ultralytics.__file__).parent / "cfg" / "datasets"
def load(f):
    d = YAML.load(cfg / f)["names"]
    return list(d.values()) if isinstance(d, dict) else list(d)

def clean(n):
    n = re.sub(r"_\(.*?\)", "", str(n))           # bow_(decorative_ribbons) -> bow
    n = n.split("/")[0]                              # cantaloup/cantaloupe -> cantaloup
    n = n.replace("_", " ").strip().lower()
    return re.sub(r"\s+", " ", n)

EXTRA = """
man woman boy girl baby child toddler teenager adult newborn elderly person bride groom student
apple banana orange mango pineapple watermelon grape strawberry lemon pear peach cherry papaya coconut avocado pomegranate kiwi
tomato plantain guava pawpaw tangerine grapefruit lime melon fig date blueberry raspberry cashew sugarcane cucumber carrot onion
pepper chili garlic ginger potato sweet potato yam cassava cabbage lettuce spinach okra eggplant pumpkin corn maize bean peanut
bread egg rice cake pizza burger sandwich fries donut cookie chocolate candy ice cream
smartphone mobile phone tablet laptop desktop computer monitor keyboard computer mouse headphones earbuds earphones smartwatch wristwatch
power bank portable charger charger charging cable usb cable usb flash drive memory card hard drive router modem speaker bluetooth speaker
remote control game controller camera webcam tripod drone microphone ring light selfie stick power strip extension cord plug socket adapter
light bulb flashlight torch lamp fan standing fan ceiling fan calculator printer scanner projector television tv set top box
phone case phone stand sim card battery batteries electric kettle blender microwave oven toaster iron hair dryer rice cooker gas cooker
spoon fork knife teaspoon tablespoon chopsticks plate bowl cup mug glass drinking glass water bottle bottle flask thermos jug pitcher
kettle teapot pot cooking pot frying pan pan saucepan lid spatula ladle whisk grater peeler can opener bottle opener cutting board
colander strainer tray basin bucket plastic bucket calabash tupperware plastic container food container lunch box lunchbox jar plastic bag
paper bag nylon bag sachet water sachet carton box cardboard box gift box tin can bottle cap straw napkin tissue paper foil
handbag backpack school bag laptop bag tote bag purse wallet suitcase duffel bag travel bag shopping bag belt bag clutch
shoe shoes sneakers sandals slippers flip flops boots high heels heels loafers football boots cleat sock socks
shirt t-shirt trousers jeans shorts skirt dress jacket coat hoodie sweater suit tie cap hat beanie scarf glove gloves sunglasses glasses
watch necklace bracelet ring earring umbrella handkerchief wig head tie
chair stool bench table desk bed mattress pillow blanket sofa couch wardrobe shelf cabinet mirror curtain carpet rug door window
toothbrush toothpaste soap sponge towel comb hairbrush razor perfume lotion cream bottle deodorant sanitizer tissue box toilet paper
pen pencil eraser ruler notebook book exercise book textbook paper folder stapler scissors tape glue marker highlighter calculator
hammer screwdriver pliers wrench saw drill tape measure ladder rope padlock lock key keys broom mop dustpan trash can bin
ball football basketball teddy bear doll toy car lego guitar drum piano bicycle motorcycle tricycle car bus truck van
dog cat chicken goat sheep cow pig horse bird fish rabbit
""".replace("\n", " ")
# phrases above are space separated; keep multi-word ones by splitting on known multiword list
MULTI = ["sweet potato","ice cream","computer mouse","power bank","portable charger","usb cable","usb flash drive","memory card","hard drive",
 "bluetooth speaker","remote control","game controller","ring light","selfie stick","power strip","extension cord","light bulb","standing fan",
 "ceiling fan","set top box","phone case","phone stand","sim card","electric kettle","hair dryer","rice cooker","gas cooker","drinking glass",
 "water bottle","cooking pot","frying pan","can opener","bottle opener","cutting board","plastic bucket","plastic container","food container",
 "lunch box","plastic bag","paper bag","nylon bag","water sachet","cardboard box","gift box","tin can","school bag","laptop bag","tote bag",
 "duffel bag","travel bag","shopping bag","belt bag","high heels","flip flops","football boots","head tie","tissue box","toilet paper",
 "exercise book","tape measure","trash can","teddy bear","toy car","mobile phone","desktop computer","charging cable","sweet corn"]
words = EXTRA
found = []
for m in sorted(MULTI, key=len, reverse=True):
    if m in words:
        found.append(m); words = words.replace(m, " ")
found += words.split()

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from vision.detector import is_scenery
seen, out = {"person", "people"}, []     # 'person' is left out on purpose so people get a specific name (man, woman, boy...)
for n in [clean(x) for x in found] + [clean(x) for x in load("lvis.yaml")] + [clean(x) for x in load("Objects365.yaml")]:
    if n and n not in seen and not is_scenery(n):
        seen.add(n); out.append(n)
Path("data").mkdir(exist_ok=True)
Path("data/vocab.txt").write_text("\n".join(out) + "\n", encoding="utf-8")
print(len(out), "words")
