"""Apply fixed Lab-lightness CLAHE to the first five Pure-GT evaluation PNGs."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from brisque import BRISQUE
from pyfade import fade_array


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', required=True, help='Pure-GT eval output directory')
    parser.add_argument('--output', required=True)
    parser.add_argument('--brisque-model-dir', required=True)
    args = parser.parse_args()
    source = Path(args.input)
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=False)
    model_dir = Path(args.brisque_model_dir)
    metric = BRISQUE(model_path={'svm': str(model_dir / 'svm.txt'), 'normalize': str(model_dir / 'normalize.pickle')})
    flat = lambda x: np.array([np.asarray(v).item() for v in x], dtype=float)
    metric.scale_features = lambda f: -1 + 2 * (flat(f) - flat(metric.scale_params['min_'])) / (flat(metric.scale_params['max_']) - flat(metric.scale_params['min_']))
    results = []
    for i in range(5):
        image = cv2.imdecode(np.fromfile(source / f'{i:03}.png', dtype=np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            raise FileNotFoundError(source / f'{i:03}.png')
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
        lab[:, :, 0] = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(lab[:, :, 0])
        result = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
        ok, encoded = cv2.imencode('.png', cv2.cvtColor(result, cv2.COLOR_RGB2BGR))
        if not ok:
            raise RuntimeError('PNG encoding failed')
        (out / f'{i:03}.png').write_bytes(encoded.tobytes())
        results.append({'id': i, 'fade': float(fade_array(result)), 'brisque': float(metric.score(result))})
    means = {k: float(np.mean([r[k] for r in results])) for k in ('fade', 'brisque')}
    (out / 'metrics.json').write_text(json.dumps({'count': 5, 'means': means, 'rows': results}, indent=2), encoding='utf8')
    print(json.dumps(means, indent=2))


if __name__ == '__main__':
    main()
