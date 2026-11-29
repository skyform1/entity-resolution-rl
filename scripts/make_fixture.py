"""Tiny offline fixture (products + music tracks) so the whole pipeline runs with no downloads or GPU."""
from __future__ import annotations

import os
import random
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from erg.data.corrupt import synthesize  # noqa: E402
from erg.data.schema import Pair, Record, write_jsonl  # noqa: E402

PRODUCTS = [
    ("Sony WH-1000XM5 Wireless Noise Cancelling Headphones Black", "Sony", "WH1000XM5/B", "349.99"),
    ("Apple AirPods Pro 2nd Generation with MagSafe Case", "Apple", "MTJV3AM/A", "249.00"),
    ("Samsung 65 inch QN90C Neo QLED 4K Smart TV", "Samsung", "QN65QN90CAFXZA", "1599.99"),
    ("Logitech MX Master 3S Performance Wireless Mouse Graphite", "Logitech", "910-006556", "99.99"),
    ("Bose QuietComfort Ultra Earbuds Black", "Bose", "882826-0010", "299.00"),
    ("Canon EOS R6 Mark II Mirrorless Camera Body", "Canon", "5666C002", "2499.00"),
    ("Dell UltraSharp 27 4K USB-C Hub Monitor U2723QE", "Dell", "U2723QE", "579.99"),
    ("Anker 737 Power Bank 24000mAh 140W", "Anker", "A1289", "109.99"),
    ("Garmin Forerunner 265 GPS Running Smartwatch", "Garmin", "010-02810-00", "449.99"),
    ("Nintendo Switch OLED Model White", "Nintendo", "HEGSKAAAA", "349.99"),
]
TRACKS = [
    ("Midnight Signals", "Aria Vale", "Night Transit", "ISRC GBXYZ2400001"),
    ("Paper Lanterns", "The Low Tides", "Harbour Lights", "ISRC USABC2300417"),
    ("Concrete Garden featuring Milo Reyes", "Sena K", "Concrete Garden", "ISRC DEQRS2500123"),
    ("Slow Orbit", "Northbound Collective", "Slow Orbit EP", "ISRC FRTUV2200088"),
    ("Glass Hours", "June Okafor", "Glass Hours", "ISRC NLWXY2400520"),
    ("Static Bloom", "Kite Theory", "Static Bloom", "ISRC SEABC2100311"),
]


def main(out="data/fixtures"):
    os.makedirs(out, exist_ok=True)
    prods = [Record(f"p{i}", {"title": t, "brand": b, "model": m, "price": pr}, "fixture")
             for i, (t, b, m, pr) in enumerate(PRODUCTS)]
    tracks = [Record(f"t{i}", {"title": t, "artist": a, "release": r, "code": c}, "fixture")
              for i, (t, a, r, c) in enumerate(TRACKS)]
    rng = random.Random(0)
    pairs = synthesize(prods, "products", 60, seed=1) + synthesize(tracks, "music", 40, seed=2)
    # natural negatives: different entities
    for recs, ds in ((prods, "products"), (tracks, "music")):
        for _ in range(15):
            a, b = rng.sample(recs, 2)
            pairs.append(Pair(a, b, 0, ds, "natural"))
    rng.shuffle(pairs)
    write_jsonl(pairs, os.path.join(out, "fixture.jsonl"))
    print(f"wrote {len(pairs)} pairs to {out}/fixture.jsonl")


if __name__ == "__main__":
    main(*sys.argv[1:])
