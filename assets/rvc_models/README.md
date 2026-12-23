# Musica RVC v2 声线模型目录（Drop-in 自动扫描）

将合规授权或自录训练的 RVC v2 模型放入本目录，无需重启或改代码，工作台 `GET /api/v1/system/timbres` 会自动扫描识别：

```text
assets/rvc_models/
├── indie_male_baritone/
│   ├── indie_male_baritone.pth
│   └── added_IVF_indie_male_baritone_v2.index   # 可选特征索引文件
└── bright_pop_female/
    └── bright_pop_female.pth
```

> **商用合规红线**：商业发行请确保所用 `.pth` / `.index` 声线模型来源于合规开源授权数据集或已获歌手书面授权，严禁使用未经授权的真人/明星声纹模型。
