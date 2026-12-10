"""Training data for the second round (approved by the author 2026-12-10, ~30 GB):
ASVspoof 5 train parts aa-ac + protocols (Zenodo 14498691) and FLEURS kk/ru/en (real speech only, CC-BY).
python -m pipeline.download_v2   (resumable)"""
from pipeline.download import fetch, log, DL

Z = "https://zenodo.org/api/records/14498691/files/{}/content"
H = "https://huggingface.co/datasets/google/fleurs/resolve/main/data/{}"
FILES = {}
for n, size, md5 in (("ASVspoof5_protocols.tar.gz", 20669392, "865d0e894ea9f686f0f37e5ae3ae3616"),
                     ("flac_T_aa.tar", 7522498560, "b0cc86b14826a7701b52aad4f53daf9c"),
                     ("flac_T_ab.tar", 7489587200, "d05be3f4be7a343fdbdd0ed29fdff2e1"),
                     ("flac_T_ac.tar", 7497256960, "70d1ba4ad75a20aef3dae541fbd321e3")):
    FILES[n] = dict(url=Z.format(n), size=size, md5=md5)
for lang in ("kk_kz", "ru_ru", "en_us"):
    for split in ("train", "dev"):
        FILES[f"fleurs_{lang}_{split}.tar.gz"] = dict(url=H.format(f"{lang}/audio/{split}.tar.gz"), size=None, md5=None)
        FILES[f"fleurs_{lang}_{split}.tsv"] = dict(url=H.format(f"{lang}/{split}.tsv"), size=None, md5=None)

if __name__ == "__main__":
    DL.mkdir(parents=True, exist_ok=True)
    for name, meta in FILES.items():
        for attempt in range(5):
            try:
                if fetch(name, meta):
                    break
            except Exception as e:
                log(f"{name}: FAILED {e!r}")
    log("download_v2 finished")
