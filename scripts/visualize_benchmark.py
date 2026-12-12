"""Render five-method top-5 contact sheets for the report; images stay local."""
import argparse
import json
from pathlib import Path
import textwrap

from PIL import Image, ImageDraw, ImageFont, ImageOps

ROOT = Path(__file__).resolve().parent.parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--queries', nargs='+', default=['Q07', 'Q03', 'Q09'])
    args = parser.parse_args()
    protocol = json.loads((ROOT / 'results/protocol.json').read_text(encoding='utf-8'))
    report = json.loads((ROOT / 'results/benchmark.json').read_text(encoding='utf-8'))
    font = ImageFont.load_default(size=17)
    small = ImageFont.load_default(size=14)
    target = ROOT / 'results/vis'
    target.mkdir(exist_ok=True)
    for query_id in args.queries:
        index = next(i for i, q in enumerate(protocol['queries']) if q['query_id'] == query_id)
        query = protocol['queries'][index]['query']
        relevant = set(protocol['truths']['text'][query_id])
        sheet = Image.new('RGB', (1500, 1100), 'white')
        draw = ImageDraw.Draw(sheet)
        draw.text((20, 12), query_id + ' - ' + '\n'.join(textwrap.wrap(query, width=145)), fill='black', font=font)
        draw.text((20, 70), 'Green = relevant under automated labels; no independent human verification. Same 50-image DB; fixed query.', fill='black', font=small)
        for row, method in enumerate(protocol['methods']):
            result = report['methods'][method]['queries'][index]
            y = 110 + row * 195
            draw.text((20, y), f'{method} | first relevant rank: {result["metrics"]["text"]["first_relevant_rank"]}', fill='black', font=font)
            for col, item in enumerate(result['ranking'][:5]):
                image_id = item['image_id']; x = 20 + col * 295
                with Image.open(ROOT / 'data/raw_images/db' / (image_id + '.jpg')) as image:
                    tile = ImageOps.contain(image.convert('RGB'), (280, 140))
                sheet.paste(tile, (x + (280 - tile.width) // 2, y + 27))
                draw.rectangle((x, y + 25, x + 280, y + 168), outline='green' if image_id in relevant else 'gray', width=4)
                draw.text((x + 4, y + 170), f'#{col + 1} {image_id}' + (' [relevant]' if image_id in relevant else ''), fill='black', font=small)
        path = target / f'{query_id}_five_methods.jpg'
        sheet.save(path, quality=90)
        print(path)


if __name__ == '__main__':
    main()
