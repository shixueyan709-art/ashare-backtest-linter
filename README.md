# A 股回测体检工具

一个零第三方依赖的 Python 静态体检工具。它不执行策略代码，只解析 AST 与文本规则，
用于快速发现回测中常见的“新手坑”，并生成可视化报告。

## 八项检查

1. 未来函数
2. 过拟合
3. 滑点
4. 手续费
5. 幸存者偏差
6. T+1 交易
7. 涨跌停与停牌
8. 参数高原测试

> 静态分析只能发现可疑模式，不能证明策略没有问题。最终仍需结合真实数据、引擎行为和样本外回测。

## 使用方式

### 本地网页界面

```bash
python3 main.py --serve
```

打开 `http://127.0.0.1:8000`，粘贴策略代码后点击“开始体检”。

### 命令行与 HTML 报告

```bash
python3 main.py --input strategy.py --output report.html
```

直接传入代码：

```bash
python3 main.py --code "signal = close.shift(-1)" --json
```

也可以从标准输入读取：

```bash
cat strategy.py | python3 main.py --output report.html
```

## 测试

```bash
python3 -m unittest -v
```
