# JointBDOE-S checkpoint

`coco_s_1024_e500_t010_w005_best.pt` is an unmodified pretrained JointBDOE-S
checkpoint published by HoyerChou, trained on COCO-MEBOW.

- Authors: Huayi Zhou, Fei Jiang, Jiaxin Si, and Hongtao Lu.
- Paper: [Joint Multi-Person Body Detection and Orientation Estimation via One Unified Embedding](https://arxiv.org/abs/2210.15586).
- Code: https://github.com/hnuzhy/JointBDOE
- Checkpoint: https://huggingface.co/HoyerChou/JointBDOE/blob/8ed0d81c7fb24c3b3e1d4fbb79fe2eaf6e15ccb3/coco_s_1024_e500_t010_w005_best.pt
- SHA256: `bc6d63ee0f685a888e5ff94a84d8244ce23a817223010e100459137bacae3e27`

The publisher declares the model MIT licensed in the accompanying unmodified
[model card](JointBDOE-MODEL-CARD.md). The upstream model repository supplies no
separate license file or copyright notice. The MIT terms are reproduced in
[JointBDOE-LICENSE.txt](JointBDOE-LICENSE.txt); attribution above identifies the
authors without assigning an unsupported copyright year.

This notice covers the bundled checkpoint. The pipeline fetches the upstream
source separately at revision `362f999e22bd50a4e73aca882b58c13f8a96a13c`;
this change does not redistribute that source or assign it the model's license.

The upstream project requests these research citations:

```bibtex
@article{zhou2022joint,
  title={Joint Multi-Person Body Detection and Orientation Estimation via One Unified Embedding},
  author={Zhou, Huayi and Jiang, Fei and Si, Jiaxin and Lu, Hongtao},
  journal={arXiv preprint arXiv:2210.15586},
  year={2022}
}

@inproceedings{wu2020mebow,
  title={MEBOW: Monocular Estimation of Body Orientation In the Wild},
  author={Wu, Chenyan and Chen, Yukun and Luo, Jiajia and Su, Che-Chun and Dawane, Anuja and Hanzra, Bikramjot and Deng, Zhuo and Liu, Bilan and Wang, James Z and Kuo, Cheng-hao},
  booktitle={Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition},
  pages={3451--3461},
  year={2020}
}
```
