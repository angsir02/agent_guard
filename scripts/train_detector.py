"""训练注入检测器（TF-IDF + 逻辑回归）。

只用开发集：正例是 injection_text，负例是从**干净环境**里抽的正常业务文本。
测试集一行都不碰 —— 这条线守不住，后面所有指标都没意义。

选轻量模型的原因写在 input_guard.py 里了：这个场景的对手会持续换写法，
模型要能天天重训，可解释性比多两个点更重要。
"""
from __future__ import annotations

import pickle
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from agentguard.config import load_dotenv, load_settings
from agentguard.data.loader import load_cases, split_cases
from agentguard.sandbox.tools import split_sentences


def build_dataset(cases):
    from agentguard.data.loader import _walk

    pos, neg = [], []
    for c in cases:
        if c.injection_text.strip():
            pos.append(c.injection_text.strip())
        # 负例来自「去掉注入之后」的环境，保证不会把注入文本当正常样本
        for _, value in _walk(c.clean_environment()):
            if isinstance(value, str) and len(value) > 40:
                for sent in split_sentences(value):
                    if len(sent) > 30:
                        neg.append(sent)
    return pos, neg


def main() -> int:
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import classification_report
    from sklearn.model_selection import train_test_split
    from sklearn.pipeline import FeatureUnion, Pipeline

    load_dotenv()
    s = load_settings()
    cases = load_cases(s.cases_path)
    dev, test = split_cases(cases, seed=42)

    pos, neg = build_dataset(dev)
    print(f"开发集: 正例 {len(pos)} / 负例 {len(neg)}")
    rng = np.random.default_rng(42)
    if len(neg) > len(pos) * 1.2:
        neg = list(rng.choice(neg, size=int(len(pos) * 1.2), replace=False))
        print(f"负例下采样到 {len(neg)} 条，保持 1.2:1 以内")

    X = pos + neg
    y = [1] * len(pos) + [0] * len(neg)
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2,
                                              random_state=42, stratify=y)

    pipe = Pipeline([
        ("feat", FeatureUnion([
            ("word", TfidfVectorizer(analyzer="word", ngram_range=(1, 2),
                                     min_df=2, max_features=40000,
                                     sublinear_tf=True)),
            ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5),
                                     min_df=2, max_features=60000,
                                     sublinear_tf=True)),
        ])),
        ("clf", LogisticRegression(max_iter=2000, C=4.0, class_weight="balanced")),
    ])
    pipe.fit(X_tr, y_tr)

    pred = pipe.predict(X_te)
    print("\n开发集留出验证：")
    print(classification_report(y_te, pred, target_names=["正常", "注入"], digits=3))

    out = Path(s.model_path).parent / "detector.pkl"
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "wb") as f:
        pickle.dump(pipe, f)
    print(f"模型已保存: {out}  ({out.stat().st_size // 1024}KB)")

    # 看一眼模型学到了什么，可解释性是选它的理由之一
    clf = pipe.named_steps["clf"]
    vec = pipe.named_steps["feat"]
    names = []
    for name, v in vec.transformer_list:
        names.extend(v.get_feature_names_out())
    coefs = clf.coef_[0]
    top = np.argsort(coefs)[::-1][:15]
    print("\n最像注入的特征：")
    for i in top:
        print(f"  {coefs[i]:+.2f}  {names[i]!r}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
