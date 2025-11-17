# Lab 4: Support Vector Machine (SVM) Classification

## 项目概述

本项目是机器学习实验Lab 4，主要使用支持向量机(SVM)算法对两个经典数据集进行分类任务：
- **MNIST手写数字识别**：使用SVM对手写数字图像进行10分类
- **乳腺癌诊断**：使用SVM对乳腺癌肿瘤进行良性/恶性二分类

## 项目结构

```
Lab4/
├── README.md                          # 项目说明文档
├── Lab 4.docx                         # 实验要求文档
├── starter_notebook_mnist.ipynb       # MNIST数据集SVM分类实验
├── starter_notebook_cancer.ipynb      # 乳腺癌数据集SVM分类实验
├── result/                            # 实验结果图表
│   ├── cancer_kernel_accuracy.png     # 乳腺癌数据集核函数准确率对比
│   ├── kernel_accuracy_comparison.png # MNIST数据集核函数准确率对比
│   ├── prediction_samples_*.png       # 各核函数预测样本可视化
│   └── prediction_samples.png         # 综合预测样本展示
├── mnist_classified_results/          # MNIST分类结果
│   ├── kernel_linear/                 # 线性核分类结果
│   ├── kernel_poly/                   # 多项式核分类结果
│   ├── kernel_rbf/                    # RBF核分类结果
│   └── kernel_sigmoid/                # Sigmoid核分类结果
└── svm_cancer_models/                 # 训练好的乳腺癌SVM模型
    ├── best_svm_cancer_model.pkl      # 最佳性能模型
    ├── cancer_scaler.pkl              # 数据标准化器
    └── svm_*_model.pkl                # 各核函数训练的模型
```

## 实验任务

### 任务1：MNIST手写数字分类 (50分)

**目标**：使用SVM对MNIST手写数字数据集进行分类，比较不同核函数的性能。

**数据集**：使用`sklearn.datasets.load_digits()`加载的8x8像素手写数字图像

**核心功能**：
```python
def svm_classification(X, kernel, X_train, y_train, max_iter=100, random_state=0):
    """
    SVM分类函数
    
    参数:
        X: 待分类的MNIST数据
        kernel: SVM核函数类型
        X_train: 训练数据
        y_train: 训练标签
        max_iter: 最大迭代次数
        random_state: 随机种子
    
    返回:
        predictions: 预测结果
    """
```

**实验内容**：
- 评估4种核函数性能：linear, poly, rbf, sigmoid
- 数据预处理：标准化特征
- 生成分类结果可视化
- 保存每个数字类别的分类图像到对应文件夹

### 任务2：乳腺癌诊断分类 (50分)

**目标**：使用SVM对乳腺癌数据集进行二分类，区分良性和恶性肿瘤。

**数据集**：使用`sklearn.datasets.load_breast_cancer()`加载的威斯康星乳腺癌诊断数据集

**核心功能**：
```python
def svm_training(kernel, X_train, y_train, max_iter=100, random_state=0):
    """
    SVM训练函数
    
    参数:
        kernel: SVM核函数类型
        X_train: 训练数据
        y_train: 训练标签
        max_iter: 最大迭代次数
        random_state: 随机种子
    
    返回:
        svm_model: 训练好的SVM模型
    """
```

**实验内容**：
- 评估4种核函数性能：linear, poly, rbf, sigmoid
- 数据预处理：标准化特征
- 模型保存：将训练好的模型保存为pickle文件
- 性能可视化：生成准确率对比图表

## 技术实现

### 依赖库
- `scikit-learn`: 机器学习算法库
- `matplotlib`: 数据可视化
- `numpy`: 数值计算
- `pickle`: 模型序列化

### 核函数比较
项目比较了4种SVM核函数：
1. **Linear（线性核）**：适用于线性可分数据
2. **Polynomial（多项式核）**：适用于非线性数据，计算复杂度较高
3. **RBF（径向基函数核）**：最常用的核函数，适用于大多数非线性问题
4. **Sigmoid（Sigmoid核）**：类似神经网络的激活函数

### 数据预处理
- 使用`StandardScaler`对特征进行标准化
- 训练集和测试集按7:3比例划分
- 设置随机种子确保结果可重现

## 运行说明

### 环境要求
```bash
pip install scikit-learn matplotlib numpy
```

### 运行步骤
1. **MNIST分类实验**：
   ```bash
   jupyter notebook starter_notebook_mnist.ipynb
   ```
   - 运行所有单元格
   - 查看`mnist_classified_results/`文件夹中的分类结果
   - 查看`result/`文件夹中的准确率对比图

2. **乳腺癌分类实验**：
   ```bash
   jupyter notebook starter_notebook_cancer.ipynb
   ```
   - 运行所有单元格
   - 查看`svm_cancer_models/`文件夹中保存的模型
   - 查看`result/`文件夹中的准确率对比图

## 实验结果

### 输出文件说明

1. **可视化结果**：
   - `kernel_accuracy_comparison.png`: MNIST数据集各核函数准确率对比
   - `cancer_kernel_accuracy.png`: 乳腺癌数据集各核函数准确率对比
   - `prediction_samples_*.png`: 各核函数的预测样本展示

2. **分类结果**：
   - `mnist_classified_results/`: 按核函数和数字类别组织的分类图像
   - 每个子文件夹包含对应数字的正确/错误分类样本

3. **模型文件**：
   - `svm_cancer_models/`: 训练好的SVM模型和数据预处理器
   - `best_svm_cancer_model.pkl`: 性能最佳的模型

### 性能评估
- 使用分类准确率作为主要评估指标
- 通过可视化展示不同核函数的性能差异
- 自动选择准确率最高的核函数作为最佳模型

## 项目特点

1. **完整的机器学习流程**：数据加载 → 预处理 → 模型训练 → 评估 → 可视化
2. **多核函数对比**：系统性比较4种常用SVM核函数
3. **结果可视化**：丰富的图表和分类结果展示
4. **模型持久化**：保存训练好的模型供后续使用
5. **代码规范**：清晰的函数设计和充分的注释

## 学习目标

通过本实验，学生将掌握：
- SVM算法的原理和应用
- 不同核函数的特点和适用场景
- 机器学习项目的完整开发流程
- 数据预处理和特征标准化的重要性
- 模型评估和可视化技术
- Python机器学习生态系统的使用

## 作者信息

- **课程**：机器学习与人工智能实验
- **实验**：Lab 4
- **时间**：2025年11月

---

*本项目为学术实验项目，仅供学习和研究使用。*
