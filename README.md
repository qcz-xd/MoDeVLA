<div align="center">

# 🤖 MoDeVLA

### Towards Efficient Embodied Reasoning: Mixture-of-Depth Compute Allocation for Vision-Language-Action Model


[![KDD 2026](https://img.shields.io/badge/KDD-2026-7B61FF?style=flat-square)](https://doi.org/10.1145/3770855.3817651)
[![Paper](https://img.shields.io/badge/Paper-PDF-B31B1B?style=flat-square&logo=adobeacrobatreader&logoColor=white)](./3770855.3817651.pdf)
[![DOI](https://img.shields.io/badge/DOI-10.1145%2F3770855.3817651-007396?style=flat-square)](https://doi.org/10.1145/3770855.3817651)

</div>

## ✨ Highlights

- **Task-driven routing:** allocates computation depth token by token according to predicted action relevance.
- **Action-aware conditioning:** combines shallow visual-spatial features with deep textual-logical features.
- **Edge efficiency:** reduces latency by about **38%** and FLOPs by **86%** on NVIDIA Jetson Orin while preserving task performance.

## 🧠 Method

<p align="center">
  <img src="assets/modevla_overview.png" width="100%" alt="MoDeVLA architecture overview">
</p>

MoDeVLA uses **Effective-Edge Flow** to reveal depth asymmetry, then applies **Mixture-of-Depth Conditioning** to spend computation where it matters most for control.

## 📊 Results

| Real-world tasks | FLOPs | Jetson Orin latency |
| :---: | :---: | :---: |
| **20** | **512.61 G** | **557.60 ms** |

<p align="center">
  <img src="assets/token_route3.png" width="100%" alt="Token-level depth allocation on real-world manipulation tasks">
  <br>
  <em>Higher-depth computation is concentrated on instruction-relevant regions.</em>
</p>

## 📖 Citation

<details>
<summary>BibTeX</summary>

```bibtex
@inproceedings{xie2026modevla,
  title     = {Towards Efficient Embodied Reasoning: Mixture-of-Depth Compute Allocation for Vision-Language-Action Model},
  author    = {Weiying Xie, Qingchen Zeng, Zihan Meng, Jiayun Tian, Sibo He, Danian Yang, Jie Du, Yunke Wang, Daixun Li, Hengyi Wang, Jitao Ma, Leyuan Fang and Yunsong Li},
  booktitle = {Proceedings of the 32nd ACM SIGKDD Conference on Knowledge Discovery and Data Mining V.2},
  pages     = {5732--5741},
  year      = {2026},
  doi       = {10.1145/3770855.3817651}
}
```

</details>
