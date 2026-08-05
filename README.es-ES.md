

# Implementación Oficial de *Proximal Diffusion Neural Sampler* (ICLR 2026)

[![Paper](https://img.shields.io/badge/Paper-arXiv-b31b1b)](https://arxiv.org/abs/2510.03824)
[![Paper](https://img.shields.io/badge/Paper-ICLR_2026-b31b1b)](https://openreview.net/forum?id=XTHQqS7ObC)

Gracias por su interés en nuestro trabajo. Actualmente estamos organizando el código de nuestro artículo y lo publicaremos antes de la conferencia en abril de 2026. ¡Queden atentos!

---

Este repositorio contiene la implementación oficial de *Proximal Diffusion Neural Sampler* (PDNS). PDNS aborda la inestabilidad al aprender un muestreador neural basado en difusión cuando la distribución objetivo es multimodal con barreras significativas que separan los modos, al resolver el problema de control óptimo estocástico mediante el método de punto proximal en el espacio de medidas de trayectorias.

Por favor, consulten la carpeta `discrete` para el código de muestreo discreto y la carpeta `continuous` para el código de muestreo continuo.

## Citación

Si este trabajo les resulta útil, por favor consideren citar nuestro artículo:

```bibtex
@inproceedings{guo2026proximal,
    title     = {Proximal Diffusion Neural Sampler},
    author    = {Wei Guo and Jaemoo Choi and Yuchen Zhu and Molei Tao and Yongxin Chen},
    booktitle = {The Fourteenth International Conference on Learning Representations},
    year      = {2026},
    url       = {https://openreview.net/forum?id=XTHQqS7ObC}
}
```

## Agradecimientos

Este repositorio se ha desarrollado basándose en [MDNS](https://github.com/yuchen-zhu-zyc/MDNS) bajo la Licencia MIT.
