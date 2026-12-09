# pixel-text-swap

**截图文字像素级替换 —— 不用 AI 生成，不用字体渲染，纯像素复制粘贴。**

通过复制同一张图里已有的字形像素来替换截图中的数字、价格、日期、分数等文字。输出结果与原图无法区分，因为每个像素都来自原图本身。

## 工作原理

1. **OCR 定位** — 使用 macOS Vision Framework 精确定位目标文字的像素位置（约 200ms）
2. **像素替换** — 将文字区域分割为字符格，从源字符复制像素块到目标位置
3. **无生成** — 输出图中的每个像素都来自原图。不渲染字体，不 AI 补绘，不做风格迁移。

完美保留：字体、抗锯齿、颜色、背景纹理、Retina 缩放

## 使用场景

- 📱 **UI 原型** — 快速调整截图中的数字，无需重新渲染
- 🧪 **测试** — 生成不同数值的测试截图
- 📊 **演示** — 调整 demo 截图中的数据
- 🎮 **游戏截图** — 修改分数、金币、属性值
- 🛒 **电商** — 预览价格变更效果

## 安装

```bash
git clone https://github.com/nicekun/pixel-text-swap.git
cd pixel-text-swap
pip install -r requirements.txt
make build
```

## 快速开始

```bash
# 一键模式：自动 OCR 定位 + 像素替换
python3 pixel_text_swap.py \
  --image screenshot.jpg \
  --from "-130.75" --to "-330.75" \
  --auto \
  --out result.jpg
```

等长替换仅更新变化的字符；变长替换固定原文字墨迹右边界，按字形宽度重排。变长模式要求字符可分割、文本不含空格，且左侧有足够空白。建议使用 PNG 验收。安装 Tesseract 后，传入 `--verify` 可对落盘图像做两种模式的 OCR 回验；比较时保留内部空格；目标文本有首尾空格时会在写图前报错。任一结果与目标文本不一致时，命令返回非零状态。

详细用法见 [README.md](README.md)（英文）。

## 许可证

MIT
