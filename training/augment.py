"""Training-only rendering of 40 augmentations and 10 development volumes."""
import hashlib
import itertools
from afas import provenance
import json
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import torch

from afas.features import Fourier, measure
from afas.lattice import ROOT, DATA, TRAIN, EXTRA, DEV, device
from sem_fastgym import oob_synth as oob
from sem_fastgym import features as fg

def featurize(x):
    if x.shape[-1] != 14 or not np.isfinite(x).all() or (x <= 0).any():
        raise ValueError("Augmentation requires 14 finite, positive measurements per frame")
    log = np.log(x.astype(np.float64))
    sect = log[...,2:].reshape(*log.shape[:-1],4,3)
    diff = (sect[...,:2,:]-sect[...,2:,:]).swapaxes(-2,-1).reshape(*log.shape[:-1],6)
    return np.concatenate([log,diff],-1)

def spatial(img):
    med = cv2.medianBlur(img,7)
    src = cv2.GaussianBlur(img.astype(np.float32),(0,0),2.)
    gx = cv2.Sobel(src,cv2.CV_32F,1,0,ksize=3)
    gy = cv2.Sobel(src,cv2.CV_32F,0,1,ksize=3)
    a = np.einsum('ij,ij->',gx,gx,dtype='f8')
    b = np.einsum('ij,ij->',gx,gy,dtype='f8')
    c = np.einsum('ij,ij->',gy,gy,dtype='f8')
    return med, (.5*(a+c-np.hypot(a-c,2*b)))/img.size


class Metrics:
    def __init__(self,dev):
        p = fg.PolarConfig(total_only=False)
        if not p.window or p.use_power or p.share_normalize or p.log_polar or p.median_ksize != 7:
            raise ValueError(f"Unexpected polar feature configuration: {p}")
        labels = np.fft.ifftshift(fg._polar_region_labels((388,388),p)).ravel()
        self.window = torch.tensor(fg._hann2d((388,388)),device=dev)
        self.ix = torch.tensor(np.flatnonzero(labels>=0),device=dev,dtype=torch.long)
        self.bins = torch.tensor(labels[labels>=0],device=dev)

    @torch.no_grad()
    def extract(self,images,pool):
        result = []
        for lo in range(0,len(images),128):
            med,grad = zip(*pool.map(spatial,images[lo:lo+128]))
            raw = torch.as_tensor(np.stack(med),device='cuda')*self.window
            spec = torch.fft.fft2(raw).abs().flatten(1).index_select(1,self.ix)
            sums = spec.new_zeros((len(raw),12))
            sums.scatter_add_(1,self.bins.expand(len(raw),-1),spec)
            bands = sums.cpu().numpy()
            result.append(featurize(np.column_stack([grad,bands.sum(1),bands])))
        arr = np.concatenate(result)
        for i in (0, len(images)//2, len(images)-1):
            np.testing.assert_allclose(arr[i],measure(images[i]),atol=1e-8,rtol=0.)
        return arr

def basis(n, dev):
    x = torch.fft.rfftfreq(n, device=dev)[None]
    y = torch.fft.fftfreq(n, device=dev)[:, None]
    return -4*np.pi**2 * torch.stack(torch.broadcast_tensors(x*x, y*y, 2*x*y)).flatten(1)


@torch.no_grad()
def simulate(v, src, donor, seed, fft, bases, dev, metrics, pool):
    dest = DATA/'features'/(v+'.npz')
    zero = (0, 0, 0)
    image = oob.GridImages((DATA/'sem_fastgym_v1'), src).image(zero)
    inputs = {
        "source": src, "donor": donor, "seed": seed,
        "image_sha256": hashlib.sha256(image.tobytes()).hexdigest(),
        "recipe": provenance.recipe("training/augment.py", "afas/features.py", "sem_fastgym/features.py",
                                    "sem_fastgym/oob_synth.py", "sem_fastgym/data/oob_beam_fits_v1.json"),
    }
    if dest.exists():
        provenance.check(dest, inputs)
        return
    fit = oob.load_bundled_fit(donor)
    cov = np.stack([fit.add_cov(p, zero) for p in itertools.product(range(-6, 7), repeat=3)])
    max_sd = np.sqrt(np.linalg.eigvalsh(cov).max())
    size = int(min(1164, max(512, 64*np.ceil((388+8*max_sd)/64))))
    pad = (size-388)//2
    if size not in bases:
        bases[size] = basis(size, dev)
    triplet = torch.tensor(cov[:, [0, 1, 0], [0, 1, 1]], device=dev, dtype=torch.float32)
    padded = torch.tensor(np.pad(image, pad, mode='symmetric'), device=dev, dtype=torch.float32)
    mu = padded.mean()
    spec = torch.fft.rfft2(padded-mu)
    gen = torch.Generator(device=dev).manual_seed(seed)
    buf = np.empty((len(cov), 388, 388), np.uint8)
    tokens = []
    for lo in range(0, len(cov), 48):
        c = triplet[lo:lo+48]
        gain = ((0.5*c) @ bases[size]).clamp_max_(0).exp_().reshape(len(c), size, -1)
        signal = torch.fft.irfft2(spec*gain)[:, pad:pad+388, pad:pad+388]+mu
        removed = 1 - (c @ bases[388]).clamp_max_(0).exp_().reshape(len(c), 388, -1)
        noise = torch.randn(signal.shape, device=dev, generator=gen)
        noise = torch.fft.irfft2(torch.fft.rfft2(noise)*(removed*(fit.noise/388**2)).sqrt())
        batch = (signal+noise).round_().clamp_(0, 255).byte()
        if lo <= len(cov)//2 < lo+len(c):
            batch[len(cov)//2-lo] = torch.as_tensor(image.copy(), device=dev)
        tokens.append(fft(batch))
        buf[lo:lo+len(c)] = batch.cpu().numpy()
    arr = torch.cat(tokens).cpu().numpy()
    if not np.isfinite(arr).all() or not np.array_equal(buf[len(buf) // 2], image):
        raise ValueError(f"{v}: nonfinite features or changed reference frame for {src}")
    raw = metrics.extract(buf, pool)
    tmp = dest.with_suffix('.partial.npz')
    np.savez(tmp, tok=arr[:, :240].reshape(-1,15,16), floor=arr[:, 240], raw=raw)
    tmp.replace(dest)
    provenance.record(dest, inputs)

def main():
    cv2.setNumThreads(1)
    dev = device()
    (DATA / "features").mkdir(parents=True, exist_ok=True)
    fft, bases = Fourier(dev), {388: basis(388, dev)}
    pairs = json.loads((ROOT / "configs/training_pairs.json").read_text())
    if [p[0] for p in pairs] != EXTRA + DEV or any(
            src not in TRAIN or donor not in TRAIN for _, src, donor, _ in pairs):
        raise ValueError("Invalid training split")
    metrics = Metrics(dev)
    with ThreadPoolExecutor(6) as pool:
        for args in pairs:
            simulate(*args, fft, bases, dev, metrics, pool)
            print(*args, flush=True)


if __name__ == "__main__":
    main()
