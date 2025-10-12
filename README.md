# <p align=center>`BiRefNetv2`</p>


## Upgrades
1. bb: DINOv3 with right lateral connections as the neck layers.
2. norm: LN.
3. act: GELU.
4. layer: remove deform convs.
5. TODO: inward reference: add positional encodings for patches.


## Installation

```bash
conda create -n birefnet python=3.11 -y && conda activate birefnet
pip install -r requirements.txt
```


## Contributing

We greatly welcome PRs if you have any ideas, bug fixes, and relevant issues.

## Acknowledgements

We sincerely thank the authors of following open-source projects:

- [x](https://github.com)

## Citation

```bibtex
@article{
}
```

## Contact

Feel free to drop me an email: zhengpeng0108@gmail.com.
