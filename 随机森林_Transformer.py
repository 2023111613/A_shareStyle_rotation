import os
import numpy as np
import pandas as pd
import pickle
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
import torch
import torch.nn as nn
import torch.nn.functional as F
import math
import random
import warnings
from torch.utils.data import Dataset, DataLoader
from sklearn.ensemble import RandomForestClassifier
from sklearn.cluster import KMeans  # 仅用于生成初始标签
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.metrics import silhouette_score
from sklearn.model_selection import cross_val_score
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass
from datetime import datetime

# 导入可视化模块
from enhanced_visualization import PCAVisualizer, TransformerVisualizer

warnings.filterwarnings('ignore')
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Arial Unicode MS', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False


@dataclass
class ImprovedConfig:

    data_dir: str = './data'
    
    # 【新增】时间段配置
    start_date: Optional[str] = 20250101   # 分析起始日期，格式: 'YYYYMMDD' 或 'YYYY-MM-DD'，None表示使用数据最早日期
    end_date: Optional[str] = 20251230     # 分析结束日期，格式: 'YYYYMMDD' 或 'YYYY-MM-DD'，None表示使用数据最新日期
    
    lookback: int = 120              # 主窗口
    lookback_short: int = 20         # 短期窗口 (1个月)
    lookback_medium: int = 60        # 中期窗口 (3个月)
    lookback_long: int = 120         # 长期窗口 (6个月)
    use_multiscale: bool = True      # 是否使用多尺度特征
    
    predict_horizon: int = 20        # 预测周期
    rebalance_freq: int = 20         # 再平衡频率
  
    d_model: int = 128               # 64 -> 128
    n_heads: int = 8                 # 4 -> 8
    n_layers: int = 3                # 2 -> 3
    dropout: float = 0.15            # 0.1 -> 0.15

    epochs: int = 100                # 60 -> 100
    lr: float = 0.0005               # 0.001 -> 0.0005
    batch_size: int = 64             # 32 -> 64
    warmup_epochs: int = 10          # 新增：学习率预热
    

    min_k: int = 4
    max_k: int = 12                  # 10 -> 12
    use_weighted_clustering: bool = True  # 是否使用因子加权
    
    # 【新增】随机森林参数
    rf_n_estimators: int = 100       # 随机森林树的数量
    rf_max_depth: int = 10           # 树的最大深度
    rf_min_samples_split: int = 5    # 最小分裂样本数
    rf_min_samples_leaf: int = 2     # 叶节点最小样本数
    
    
    cost_rate: float = 0.0015
    min_pred_threshold: float = 0.003
    top_k_stocks: int = 10
    

    use_augmentation: bool = True
    noise_level: float = 0.005
    n_augments: int = 2
    
    @property
    def device(self):
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    def normalize_date(self, date_str: Optional[str]) -> Optional[str]:
        """
        【新增】标准化日期格式为 YYYYMMDD
        支持多种输入格式: YYYYMMDD, YYYY-MM-DD, YYYY/MM/DD
        """
        if date_str is None:
            return None
        date_clean = str(date_str).replace('-', '').replace('/', '').replace(' ', '')[:8]
        return date_clean
    
    def get_normalized_start_date(self) -> Optional[str]:
        """获取标准化后的起始日期"""
        return self.normalize_date(self.start_date)
    
    def get_normalized_end_date(self) -> Optional[str]:
        """获取标准化后的结束日期"""
        return self.normalize_date(self.end_date)
    
    def print_config(self):
        """打印配置摘要"""
        print("\n" + "=" * 60)
        print("【配置摘要】")
        print("=" * 60)
        
        # 【新增】打印时间段配置
        start_display = self.start_date if self.start_date else "数据起始"
        end_display = self.end_date if self.end_date else "数据末尾"
        print(f"  时间范围: {start_display} ~ {end_display}")
        
        print(f"  回看窗口: {self.lookback}天 (多尺度: {self.use_multiscale})")
        if self.use_multiscale:
            print(f"    - 短期: {self.lookback_short}天")
            print(f"    - 中期: {self.lookback_medium}天")
            print(f"    - 长期: {self.lookback_long}天")
        print(f"  模型: d_model={self.d_model}, heads={self.n_heads}, layers={self.n_layers}")
        print(f"  训练: epochs={self.epochs}, lr={self.lr}, batch={self.batch_size}")
        print(f"  随机森林: n_estimators={self.rf_n_estimators}, max_depth={self.rf_max_depth}")
        print(f"  分类: K范围=[{self.min_k}, {self.max_k}], 加权={self.use_weighted_clustering}")
        print(f"  数据增强: {self.use_augmentation}")
        print("=" * 60)


CONFIG = ImprovedConfig()


class LocalDataLoader:
    """本地数据加载器 - 兼容 data_fetcher.py 输出格式"""
    
    def __init__(self, data_dir: str):
        self.data_dir = data_dir
        self.metadata = None
        self.stock_pool = None
        self.industry_data = None
        self.factors_dict = None
        self.returns_matrix = None
        self.trading_days = None
        
    def check_data_exists(self) -> bool:
        """检查数据文件是否存在"""
        required_files = [
            'metadata.pkl',
            'stock_pool.csv',
            'returns_matrix.pkl',
            'factors_dict.pkl',
            'trading_days.csv'
        ]
        
        missing = []
        for f in required_files:
            path = os.path.join(self.data_dir, f)
            if not os.path.exists(path):
                missing.append(f)
        
        if missing:
            print(f"✗ 缺少数据文件: {missing}")
            print(f"  请先运行 data_fetcher.py 获取数据")
            return False
        return True
    
    def load_all(self) -> bool:
        """加载所有数据"""
        print("【数据加载】从本地加载数据...")
        
        if not self.check_data_exists():
            return False
        
        try:
            # 1. 加载元数据
            with open(os.path.join(self.data_dir, 'metadata.pkl'), 'rb') as f:
                self.metadata = pickle.load(f)
            print(f"  ✓ 元数据: {self.metadata['start_date']} ~ {self.metadata['end_date']}")
            
            # 2. 加载股票池
            self.stock_pool = pd.read_csv(
                os.path.join(self.data_dir, 'stock_pool.csv'),
                dtype={'ticker': str}
            )
            print(f"  ✓ 股票池: {len(self.stock_pool)} 只股票")
            
            # 3. 加载行业数据
            industry_path = os.path.join(self.data_dir, 'industry.csv')
            if os.path.exists(industry_path):
                self.industry_data = pd.read_csv(industry_path, dtype={'ticker': str})
                print(f"  ✓ 行业数据: {len(self.industry_data)} 条")
            
            # 4. 加载因子数据
            with open(os.path.join(self.data_dir, 'factors_dict.pkl'), 'rb') as f:
                self.factors_dict = pickle.load(f)
            print(f"  ✓ 因子数据: {len(self.factors_dict)} 期")
            
            # 5. 加载收益率矩阵
            self.returns_matrix = pd.read_pickle(
                os.path.join(self.data_dir, 'returns_matrix.pkl')
            )
            print(f"  ✓ 收益率矩阵: {self.returns_matrix.shape}")
            
            # 6. 加载交易日
            trading_days_df = pd.read_csv(
                os.path.join(self.data_dir, 'trading_days.csv')
            )
            self.trading_days = trading_days_df['trading_date'].tolist()
            print(f"  ✓ 交易日: {len(self.trading_days)} 天")
            
            return True
            
        except Exception as e:
            print(f"✗ 数据加载失败: {e}")
            import traceback
            traceback.print_exc()
            return False
    
    def filter_by_date_range(self, start_date: Optional[str], end_date: Optional[str]) -> Tuple[pd.DataFrame, List[str]]:
        """
        【新增】根据日期范围过滤数据
        
        Args:
            start_date: 起始日期 (YYYYMMDD格式)
            end_date: 结束日期 (YYYYMMDD格式)
            
        Returns:
            filtered_returns: 过滤后的收益率矩阵
            filtered_dates: 过滤后的日期列表
        """
        all_dates = sorted(self.returns_matrix.index.tolist())
        
        # 标准化所有日期
        normalized_dates = [self._normalize_date(str(d)) for d in all_dates]
        date_mapping = {norm: orig for norm, orig in zip(normalized_dates, all_dates)}
        
        # 过滤日期
        if start_date:
            start_norm = self._normalize_date(start_date)
            normalized_dates = [d for d in normalized_dates if d >= start_norm]
        
        if end_date:
            end_norm = self._normalize_date(end_date)
            normalized_dates = [d for d in normalized_dates if d <= end_norm]
        
        # 获取原始日期格式
        filtered_orig_dates = [date_mapping[d] for d in normalized_dates if d in date_mapping]
        
        if not filtered_orig_dates:
            print(f"⚠ 警告：指定的日期范围内没有数据")
            return self.returns_matrix, all_dates
        
        # 过滤收益率矩阵
        filtered_returns = self.returns_matrix.loc[filtered_orig_dates]
        
        print(f"  ✓ 日期过滤: {filtered_orig_dates[0]} ~ {filtered_orig_dates[-1]} ({len(filtered_orig_dates)} 天)")
        
        return filtered_returns, filtered_orig_dates
    
    def get_factor_snapshot(self, date: str) -> Optional[pd.DataFrame]:
        """获取指定日期的因子快照"""
        date_normalized = self._normalize_date(date)
        
        if date_normalized in self.factors_dict:
            return self.factors_dict[date_normalized].copy()
        
        if date in self.factors_dict:
            return self.factors_dict[date].copy()
        
        available_dates = sorted(self.factors_dict.keys())
        date_mapping = {self._normalize_date(d): d for d in available_dates}
        normalized_dates = sorted(date_mapping.keys())
        
        earlier_dates = [d for d in normalized_dates if d <= date_normalized]
        
        if earlier_dates:
            nearest_normalized = earlier_dates[-1]
            nearest_original = date_mapping[nearest_normalized]
            return self.factors_dict[nearest_original].copy()
        
        if available_dates:
            return self.factors_dict[available_dates[-1]].copy()
        
        return None
    
    def _normalize_date(self, date: str) -> str:
        """标准化日期格式为 YYYYMMDD"""
        date_clean = str(date).replace('-', '').replace('/', '').replace(' ', '')[:8]
        return date_clean
    
    def get_tickers(self) -> List[str]:
        """获取股票列表"""
        return self.stock_pool['ticker'].tolist()
    
    def _standardize_ticker(self, ticker: str) -> str:
        """标准化股票代码"""
        ticker = str(ticker)
        for suffix in ['.SZ', '.SH', '.sz', '.sh', '.XSHE', '.XSHG']:
            ticker = ticker.replace(suffix, '')
        return ticker.zfill(6)
    
    def get_matching_tickers(self, factor_tickers: List[str], return_tickers: List[str]) -> Dict[str, str]:
        """获取因子数据和收益率矩阵之间的股票代码映射"""
        factor_std = {self._standardize_ticker(t): t for t in factor_tickers}
        return_std = {self._standardize_ticker(t): t for t in return_tickers}
        
        mapping = {}
        for std_code, factor_code in factor_std.items():
            if std_code in return_std:
                mapping[factor_code] = return_std[std_code]
        
        return mapping



class ImprovedClusterEngine:
    """
    改进版随机森林分类引擎
    
    核心特点：
    1. 使用随机森林进行股票分类（替代KMeans）
    2. 提供特征重要性分析
    3. 支持交叉验证评估
    4. 非线性关系捕捉能力强
    """
    
    def __init__(self, config: ImprovedConfig):
        self.config = config
        self.factor_cols = ['Size', 'Value', 'Quality', 'Growth', 'Momentum', 'Volatility']
        self.scaler = StandardScaler()
        self.minmax_scaler = MinMaxScaler()
        self.pca = None
        self.rf_model = None  # 随机森林模型
        self.kmeans = None    # 保留用于生成初始标签
        self.X_pca = None
        self.best_k = 5
        self.factor_weights = None
        self.cluster_quality_metrics = None
        self.feature_importances = None  # 新增：特征重要性
        
    def compute_factor_weights(self, df_factors: pd.DataFrame) -> Dict[str, float]:
        """
        【改进】计算因子重要性权重
        
        基于因子的区分度（标准差）和稳定性
        高区分度的因子在分类中应该有更大权重
        """
        weights = {}
        
        for factor in self.factor_cols:
            if factor not in df_factors.columns:
                weights[factor] = 1.0
                continue
            
            factor_vals = df_factors[factor].dropna()
            
            if len(factor_vals) < 10:
                weights[factor] = 1.0
                continue
            
            # 区分度：标准差
            factor_std = factor_vals.std()
            
            # 分布偏度（绝对值越小越好，说明分布越对称）
            factor_skew = abs(factor_vals.skew())
            
            # 综合权重：区分度高、偏度小
            weight = factor_std / (1 + 0.1 * factor_skew)
            weights[factor] = max(0.5, min(2.0, weight))  # 限制在[0.5, 2.0]
        
        # 归一化
        total = sum(weights.values())
        self.factor_weights = {k: v / total * len(weights) for k, v in weights.items()}
        
        print(f"  因子权重:")
        for f, w in self.factor_weights.items():
            print(f"    - {f}: {w:.3f}")
        
        return self.factor_weights
        
    def prepare_features(self, df_features: pd.DataFrame) -> Tuple[pd.DataFrame, np.ndarray]:
        """准备分类特征（支持加权）"""
        df = df_features.copy()
        
        missing_cols = [col for col in self.factor_cols if col not in df.columns]
        if missing_cols:
            print(f"  ⚠ 缺失因子列: {missing_cols}")
            for col in missing_cols:
                df[col] = 0.0
        
        X_num = df[self.factor_cols].copy()
        X_num = X_num.fillna(X_num.median())
        X_num = X_num.fillna(0.0)
        
        # 百分位排名
        for col in self.factor_cols:
            X_num[col] = X_num[col].rank(pct=True)
        
        X_num = X_num.fillna(0.5)
        X_scaled = self.scaler.fit_transform(X_num.values)
        X_scaled = np.nan_to_num(X_scaled, nan=0.0, posinf=0.0, neginf=0.0)
        
        # 【改进】应用因子权重
        if self.config.use_weighted_clustering and self.factor_weights:
            weight_array = np.array([self.factor_weights.get(f, 1.0) for f in self.factor_cols])
            X_scaled = X_scaled * np.sqrt(weight_array)
        
        # PCA (用于可视化)
        n_components = min(4, len(self.factor_cols))
        self.pca = PCA(n_components=n_components)
        self.X_pca = self.pca.fit_transform(X_scaled)
        
        return df, X_scaled
    
    def _generate_initial_labels(self, X: np.ndarray, k: int) -> np.ndarray:
        """
        使用KMeans生成初始标签作为随机森林的训练目标
        """
        kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
        initial_labels = kmeans.fit_predict(X)
        return initial_labels
    
    def optimize_k(self, X: np.ndarray, df_factors: pd.DataFrame = None) -> Tuple[int, List[int], List[float]]:
        """
        【改进】综合优化K值（使用随机森林）
        
        评估指标：
        1. 随机森林交叉验证准确率
        2. 轮廓系数（分类质量）
        3. 分类间距离（风格区分度）
        4. 分类大小均衡度
        5. 因子区分度
        """
        print(f"  寻找最佳 K 值 ({self.config.min_k}-{self.config.max_k})...")
        print(f"  【使用随机森林方法】")
        
        k_range = list(range(self.config.min_k, self.config.max_k + 1))
        results = {}
        
        for k in k_range:
            # 生成初始标签
            initial_labels = self._generate_initial_labels(X, k)
            
            # 训练随机森林
            rf = RandomForestClassifier(
                n_estimators=self.config.rf_n_estimators,
                max_depth=self.config.rf_max_depth,
                min_samples_split=self.config.rf_min_samples_split,
                min_samples_leaf=self.config.rf_min_samples_leaf,
                random_state=42,
                n_jobs=-1
            )
            
            metrics = {}
            
            # 1. 交叉验证准确率
            cv_scores = cross_val_score(rf, X, initial_labels, cv=5, scoring='accuracy')
            metrics['cv_accuracy'] = cv_scores.mean()
            
            # 训练完整模型
            rf.fit(X, initial_labels)
            labels = rf.predict(X)
            
            # 2. 轮廓系数（分类质量）
            try:
                metrics['silhouette'] = silhouette_score(X, labels)
            except ValueError:
                metrics['silhouette'] = 0.0
            
            # 3. 计算类别中心间距离
            centers = []
            for c in range(k):
                mask = labels == c
                if mask.sum() > 0:
                    centers.append(X[mask].mean(axis=0))
            if len(centers) >= 2:
                centers = np.array(centers)
                metrics['inter_distance'] = self._compute_inter_cluster_distance(centers)
            else:
                metrics['inter_distance'] = 0.0
            
            # 4. 分类大小均衡度
            unique, counts = np.unique(labels, return_counts=True)
            metrics['balance'] = 1.0 - (np.std(counts) / (np.mean(counts) + 1e-8))
            
            # 5. 因子区分度
            if df_factors is not None and len(df_factors) == len(labels):
                metrics['factor_distinctiveness'] = self._compute_factor_distinctiveness(
                    df_factors, labels
                )
            else:
                metrics['factor_distinctiveness'] = 0.5
            
            # 6. 特征重要性一致性（标准差越小越稳定）
            importance_std = np.std(rf.feature_importances_)
            metrics['importance_stability'] = 1.0 - importance_std
            
            results[k] = metrics
        
        # 综合评分（随机森林版本）
        scores = {}
        for k, m in results.items():
            scores[k] = (
                0.25 * m['cv_accuracy'] +
                0.20 * m['silhouette'] +
                0.20 * (m['inter_distance'] / 5) +
                0.15 * m['balance'] +
                0.10 * m['factor_distinctiveness'] +
                0.10 * m['importance_stability']
            )
        
        self.best_k = max(scores, key=scores.get)
        self.cluster_quality_metrics = results
        sil_scores = [results[k]['silhouette'] for k in k_range]
        
        print(f"  ✓ 最优 K = {self.best_k}")
        print(f"    - CV Accuracy: {results[self.best_k]['cv_accuracy']:.4f}")
        print(f"    - Silhouette: {results[self.best_k]['silhouette']:.4f}")
        print(f"    - Inter-Distance: {results[self.best_k]['inter_distance']:.4f}")
        print(f"    - Balance: {results[self.best_k]['balance']:.4f}")
        print(f"    - Factor Distinctiveness: {results[self.best_k]['factor_distinctiveness']:.4f}")
        
        return self.best_k, k_range, sil_scores
    
    def _compute_inter_cluster_distance(self, centers: np.ndarray) -> float:
        """计算类别中心间平均距离"""
        n = len(centers)
        if n < 2:
            return 0
        
        distances = []
        for i in range(n):
            for j in range(i+1, n):
                dist = np.linalg.norm(centers[i] - centers[j])
                distances.append(dist)
        
        return np.mean(distances)
    
    def _compute_factor_distinctiveness(self, df_factors: pd.DataFrame, 
                                         labels: np.ndarray) -> float:
        """计算因子区分度"""
        df_temp = df_factors.copy()
        df_temp['cluster'] = labels
        
        distinctiveness_scores = []
        for factor in self.factor_cols:
            if factor in df_temp.columns:
                cluster_means = df_temp.groupby('cluster')[factor].mean()
                factor_range = cluster_means.max() - cluster_means.min()
                factor_std = df_temp[factor].std()
                if factor_std > 0:
                    distinctiveness_scores.append(factor_range / factor_std)
        
        return np.mean(distinctiveness_scores) if distinctiveness_scores else 0.5
    
    def run_clustering(self, X: np.ndarray, k: int = None) -> Tuple[np.ndarray, np.ndarray]:
        """使用随机森林执行分类"""
        k = k or self.best_k
        
        # 生成初始标签（使用KMeans）
        initial_labels = self._generate_initial_labels(X, k)
        
        # 训练随机森林
        self.rf_model = RandomForestClassifier(
            n_estimators=self.config.rf_n_estimators,
            max_depth=self.config.rf_max_depth,
            min_samples_split=self.config.rf_min_samples_split,
            min_samples_leaf=self.config.rf_min_samples_leaf,
            random_state=42,
            n_jobs=-1
        )
        self.rf_model.fit(X, initial_labels)
        
        # 预测标签
        labels = self.rf_model.predict(X)
        
        # 保存特征重要性
        self.feature_importances = dict(zip(self.factor_cols, self.rf_model.feature_importances_))
        
        print(f"\n  【随机森林特征重要性】")
        sorted_importance = sorted(self.feature_importances.items(), key=lambda x: x[1], reverse=True)
        for factor, importance in sorted_importance:
            print(f"    - {factor}: {importance:.4f}")
        
        # 保留kmeans引用以兼容旧代码
        self.kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
        self.kmeans.fit(X)
        
        # 类别对齐：按 Size 因子排序
        centers = []
        for c in range(k):
            mask = labels == c
            if mask.sum() > 0:
                centers.append(X[mask].mean(axis=0))
            else:
                centers.append(np.zeros(X.shape[1]))
        centers = np.array(centers)
        
        size_idx = 0
        sorted_idx = np.argsort(centers[:, size_idx])
        mapping = {old: new for new, old in enumerate(sorted_idx)}
        labels = np.array([mapping[l] for l in labels])
        
        return labels, X
    
    def align_clusters(self, model, X_scaled) -> Dict[int, int]:
        """类别对齐 - 兼容随机森林和KMeans"""
        if isinstance(model, RandomForestClassifier):
            labels = model.predict(X_scaled)
        else:
            # KMeans
            labels = model.predict(X_scaled)
        
        # 获取所有唯一标签
        unique_labels = np.unique(labels)
        k = len(unique_labels)
        
        # 计算每个标签的中心
        centers = []
        label_list = []
        for c in unique_labels:
            mask = labels == c
            if mask.sum() > 0:
                centers.append(X_scaled[mask].mean(axis=0))
                label_list.append(c)
        centers = np.array(centers)
        
        # 按Size因子排序
        size_col_idx = 0
        sorted_idx = np.argsort(centers[:, size_col_idx])
        
        # 创建映射：原始标签 -> 新标签（0到k-1）
        mapping = {label_list[old_idx]: new_id for new_id, old_idx in enumerate(sorted_idx)}
        return mapping
    
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """预测类别概率"""
        if self.rf_model is None:
            raise ValueError("模型尚未训练，请先调用 run_clustering")
        return self.rf_model.predict_proba(X)
    
    def get_cluster_profile(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """生成分类画像"""
        raw_profile = df.groupby('cluster')[self.factor_cols].mean()
        
        norm_profile = pd.DataFrame(
            self.minmax_scaler.fit_transform(raw_profile),
            columns=self.factor_cols,
            index=raw_profile.index
        )
        return norm_profile, raw_profile
    
    def plot_feature_importance(self):
        """可视化特征重要性"""
        if self.feature_importances is None:
            print("  ⚠ 尚未计算特征重要性")
            return
        
        fig, ax = plt.subplots(figsize=(10, 6))
        
        sorted_importance = sorted(self.feature_importances.items(), key=lambda x: x[1], reverse=True)
        factors = [item[0] for item in sorted_importance]
        importances = [item[1] for item in sorted_importance]
        
        colors = plt.cm.RdYlBu_r(np.linspace(0.2, 0.8, len(factors)))
        bars = ax.barh(factors, importances, color=colors)
        
        ax.set_xlabel('重要性', fontsize=12)
        ax.set_title('随机森林特征重要性', fontsize=14, fontweight='bold')
        ax.invert_yaxis()
        
        # 添加数值标签
        for bar, imp in zip(bars, importances):
            ax.text(bar.get_width() + 0.01, bar.get_y() + bar.get_height()/2,
                    f'{imp:.3f}', va='center', fontsize=10)
        
        plt.tight_layout()
        plt.show()


class ImprovedStyleRecognizer:
    """
    改进版风格识别器
    
    改进：
    1. 动态阈值（基于数据分布）
    2. 更丰富的风格组合识别
    3. 更详细的投资建议
    """
    
    FACTOR_SEMANTICS = {
        'Size': {
            'very_high': ('超大盘', '龙头白马、流动性极佳'),
            'high': ('大盘', '流动性好、稳定性强'),
            'mid': ('中盘', '兼具稳定与成长'),
            'low': ('小盘', '弹性大、成长空间足'),
            'very_low': ('微盘', '高弹性、高风险')
        },
        'Value': {
            'very_high': ('深度价值', '估值极低、安全边际高'),
            'high': ('价值型', '估值便宜'),
            'mid': ('均衡估值', '估值合理'),
            'low': ('成长型', '高估值反映高预期'),
            'very_low': ('高估值', '需要业绩支撑')
        },
        'Quality': {
            'very_high': ('顶级质量', 'ROE极高、盈利稳定'),
            'high': ('高质量', '盈利能力强'),
            'mid': ('质量稳定', '盈利中等'),
            'low': ('普通质量', '盈利一般'),
            'very_low': ('低质量', '盈利待改善')
        },
        'Growth': {
            'very_high': ('高速成长', '业绩爆发'),
            'high': ('稳健成长', '增长持续'),
            'mid': ('稳健增长', '增长持续'),
            'low': ('成熟期', '增长稳定'),
            'very_low': ('衰退期', '增长乏力')
        },
        'Momentum': {
            'very_high': ('超强势', '趋势加速'),
            'high': ('强势股', '趋势向上'),
            'mid': ('震荡整理', '趋势待确认'),
            'low': ('弱势', '趋势向下'),
            'very_low': ('超跌', '可能反转')
        },
        'Volatility': {
            'very_high': ('高波动', '适合短线'),
            'high': ('中高波动', '风险收益比高'),
            'mid': ('波动适中', '风险可控'),
            'low': ('低波动', '防御性强'),
            'very_low': ('超低波动', '稳健型')
        }
    }
    
    STYLE_TEMPLATES = {
        ('Size_low', 'Growth_high'): '小盘成长',
        ('Size_low', 'Volatility_high'): '微盘高弹性',
        ('Size_high', 'Value_high'): '大盘价值',
        ('Size_high', 'Quality_high'): '蓝筹白马',
        ('Quality_high', 'Growth_high'): '优质成长',
        ('Momentum_high', 'Growth_high'): '趋势成长',
        ('Value_high', 'Quality_high'): '价值质量',
        ('Volatility_low', 'Quality_high'): '稳健防御',
        ('Size_low', 'Momentum_high'): '小盘动量',
        ('Value_high', 'Momentum_low'): '价值反转',
    }
    
    def __init__(self, factor_cols: List[str]):
        self.factor_cols = factor_cols
        self.cluster_profiles = None
        self.style_labels = {}
        self.style_descriptions = {}
        self.percentile_thresholds = None
        
    def analyze_cluster(self, cluster_id: int, factor_scores: pd.Series) -> Tuple[str, str]:
        """分析单个聚类"""
        # 使用动态阈值
        thresholds = self.percentile_thresholds or {
            'very_high': 0.85, 'high': 0.65, 'low': 0.35, 'very_low': 0.15
        }
        
        factor_levels = {}
        for factor in self.factor_cols:
            score = factor_scores[factor]
            if score >= thresholds['very_high']:
                factor_levels[factor] = 'very_high'
            elif score >= thresholds['high']:
                factor_levels[factor] = 'high'
            elif score <= thresholds['very_low']:
                factor_levels[factor] = 'very_low'
            elif score <= thresholds['low']:
                factor_levels[factor] = 'low'
            else:
                factor_levels[factor] = 'mid'
        
        sorted_factors = factor_scores.sort_values(ascending=False)
        
        # 尝试模板匹配
        style_name = None
        for combo, name in self.STYLE_TEMPLATES.items():
            f1_name, f1_level = combo[0].split('_')
            f2_name, f2_level = combo[1].split('_')
            
            # 允许 very_high 匹配 high，very_low 匹配 low
            level_match = lambda actual, target: (
                actual == target or 
                (target == 'high' and actual == 'very_high') or
                (target == 'low' and actual == 'very_low')
            )
            
            if (level_match(factor_levels.get(f1_name), f1_level) and 
                level_match(factor_levels.get(f2_name), f2_level)):
                style_name = name
                break
        
        # 如果没有匹配，自动生成
        if style_name is None:
            dominant_high = sorted_factors.index[0]
            primary_level = factor_levels[dominant_high]
            primary = self.FACTOR_SEMANTICS[dominant_high].get(primary_level, ('', ''))[0]
            
            secondary_factor = sorted_factors.index[1]
            secondary_level = factor_levels[secondary_factor]
            secondary = self.FACTOR_SEMANTICS[secondary_factor].get(secondary_level, ('', ''))[0]
            
            style_name = f"{primary}{secondary}" if primary else f"风格{cluster_id}"
        
        # 生成描述
        description_parts = []
        for factor in sorted_factors.index[:3]:
            level = factor_levels[factor]
            if level != 'mid':
                desc = self.FACTOR_SEMANTICS[factor].get(level, ('', ''))[1]
                if desc:
                    description_parts.append(desc)
        
        description = "，".join(description_parts) if description_parts else "均衡配置"
        return style_name, description
    
    def fit(self, norm_profile: pd.DataFrame) -> Dict:
        """分析所有聚类"""
        self.cluster_profiles = norm_profile
        
        # 计算动态阈值
        all_values = norm_profile.values.flatten()
        self.percentile_thresholds = {
            'very_high': np.percentile(all_values, 85),
            'high': np.percentile(all_values, 65),
            'low': np.percentile(all_values, 35),
            'very_low': np.percentile(all_values, 15)
        }
        
        style_info = {}
        
        for cluster_id in norm_profile.index:
            factor_scores = norm_profile.loc[cluster_id]
            style_name, description = self.analyze_cluster(cluster_id, factor_scores)
            
            self.style_labels[cluster_id] = style_name
            self.style_descriptions[cluster_id] = description
            
            style_info[cluster_id] = {
                'name': style_name,
                'description': description,
                'dominant_factors': factor_scores.nlargest(2).index.tolist(),
                'weak_factors': factor_scores.nsmallest(2).index.tolist(),
                'scores': factor_scores.to_dict()
            }
            
        return style_info
    
    def get_style_names(self) -> List[str]:
        """返回风格名称列表"""
        return [self.style_labels.get(i, f"风格{i}") 
                for i in range(len(self.style_labels))]
    
    def get_investment_advice(self, cluster_id: int) -> str:
        """生成投资建议"""
        if cluster_id not in self.style_labels:
            return "无可用建议"
            
        factor_scores = self.cluster_profiles.loc[cluster_id]
        advice_parts = []
        
        # 动量建议
        if factor_scores['Momentum'] > 0.7:
            advice_parts.append("强趋势，可顺势而为")
        elif factor_scores['Momentum'] < 0.3:
            advice_parts.append("适合逢低布局，等待反转")
        
        # 波动率建议
        if factor_scores['Volatility'] > 0.7:
            advice_parts.append("高波动需控制仓位")
        elif factor_scores['Volatility'] < 0.3:
            advice_parts.append("低波动适合作为底仓")
        
        # 质量+价值建议
        if factor_scores['Quality'] > 0.6 and factor_scores['Value'] > 0.5:
            advice_parts.append("价值蓝筹，适合长期持有")
        
        # 成长建议
        if factor_scores['Growth'] > 0.7:
            advice_parts.append("高成长赛道，关注业绩兑现")
        
        return "；".join(advice_parts) if advice_parts else "跟踪观察"


class MultiScaleFeatureBuilder:
    """
    多尺度特征构建器
    
    核心思想：不同时间尺度捕捉不同的市场信息
    """
    
    def __init__(self, config: ImprovedConfig):
        self.config = config
        self.scales = {
            'short': config.lookback_short,
            'medium': config.lookback_medium,
            'long': config.lookback_long,
        }
    
    def build_sequential_data(self, df_index: pd.DataFrame, 
                               lookback: int = None) -> Tuple[np.ndarray, np.ndarray, List]:
        """构建序列数据（兼容原代码格式）"""
        lookback = lookback or self.config.lookback
        
        data_vals = df_index.values
        dates_list = df_index.index.tolist()
        
        X_data, y_data, valid_dates = [], [], []
        
        for t in range(lookback, len(data_vals) - self.config.predict_horizon):
            x_seq = data_vals[t - lookback:t]
            future_seq = data_vals[t:t + self.config.predict_horizon]
            y_target = np.prod(1 + future_seq, axis=0) - 1.0
            
            X_data.append(x_seq)
            y_data.append(y_target)
            valid_dates.append(dates_list[t])
        
        return (np.array(X_data, dtype=np.float32), 
                np.array(y_data, dtype=np.float32), 
                valid_dates)
    
    def build_multiscale_features(self, df_index: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray, List]:
        """
        构建多尺度统计特征
        每个尺度提取：累计收益、波动率、夏普、最大回撤、动量
        """
        data_vals = df_index.values
        dates_list = df_index.index.tolist()
        n_clusters = data_vals.shape[1]
        
        max_lookback = max(self.scales.values())
        
        X_data, y_data, valid_dates = [], [], []
        
        for t in range(max_lookback, len(data_vals) - self.config.predict_horizon):
            features = []
            
            for scale_name, lookback in self.scales.items():
                window = data_vals[t - lookback:t]
                
                for c in range(n_clusters):
                    col = window[:, c]
                    
                    # 累计收益
                    cum_return = np.prod(1 + col) - 1
                    
                    # 波动率
                    std_ret = np.std(col) + 1e-8
                    
                    # 夏普比率近似
                    mean_ret = np.mean(col)
                    sharpe = mean_ret / std_ret * np.sqrt(252)
                    
                    # 最大回撤
                    cum_nav = np.cumprod(1 + col)
                    running_max = np.maximum.accumulate(cum_nav)
                    drawdown = (cum_nav - running_max) / (running_max + 1e-8)
                    max_dd = np.min(drawdown)
                    
                    # 动量（后半段 vs 前半段）
                    mid = len(col) // 2
                    first_half = np.prod(1 + col[:mid]) - 1
                    second_half = np.prod(1 + col[mid:]) - 1
                    momentum = second_half - first_half
                    
                    features.extend([cum_return, std_ret, sharpe, max_dd, momentum])
            
            X_data.append(features)
            
            # 标签
            future_seq = data_vals[t:t + self.config.predict_horizon]
            y_target = np.prod(1 + future_seq, axis=0) - 1.0
            y_data.append(y_target)
            valid_dates.append(dates_list[t])
        
        return (np.array(X_data, dtype=np.float32), 
                np.array(y_data, dtype=np.float32), 
                valid_dates)


class DataAugmentation:
    """数据增强策略"""
    
    @staticmethod
    def noise_injection(X: np.ndarray, y: np.ndarray,
                        noise_level: float = 0.005, 
                        n_augments: int = 2) -> Tuple[np.ndarray, np.ndarray]:
        """噪声注入增强"""
        augmented_X = [X]
        augmented_y = [y]
        
        for _ in range(n_augments):
            noise = np.random.normal(0, noise_level, X.shape)
            augmented_X.append(X + noise)
            augmented_y.append(y)  # 标签不变
        
        return np.concatenate(augmented_X), np.concatenate(augmented_y)



class PositionalEncoding(nn.Module):
    """正弦位置编码"""
    def __init__(self, d_model: int, max_len: int = 500, dropout: float = 0.1):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)
        
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * 
                            (-math.log(10000.0) / d_model))
        
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)
        self.register_buffer('pe', pe)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.pe[:, :x.size(1), :]
        return self.dropout(x)


class MultiHeadSelfAttention(nn.Module):
    """多头自注意力"""
    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.1):
        super().__init__()
        assert d_model % n_heads == 0
        
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_k = d_model // n_heads
        
        self.W_q = nn.Linear(d_model, d_model)
        self.W_k = nn.Linear(d_model, d_model)
        self.W_v = nn.Linear(d_model, d_model)
        self.W_o = nn.Linear(d_model, d_model)
        
        self.dropout = nn.Dropout(dropout)
        self.scale = math.sqrt(self.d_k)
        
    def forward(self, x: torch.Tensor, return_attention: bool = False):
        batch_size, seq_len, _ = x.size()
        
        Q = self.W_q(x).view(batch_size, seq_len, self.n_heads, self.d_k).transpose(1, 2)
        K = self.W_k(x).view(batch_size, seq_len, self.n_heads, self.d_k).transpose(1, 2)
        V = self.W_v(x).view(batch_size, seq_len, self.n_heads, self.d_k).transpose(1, 2)
        
        attn_scores = torch.matmul(Q, K.transpose(-2, -1)) / self.scale
        attn_weights = F.softmax(attn_scores, dim=-1)
        attn_weights = self.dropout(attn_weights)
        
        context = torch.matmul(attn_weights, V)
        context = context.transpose(1, 2).contiguous().view(batch_size, seq_len, self.d_model)
        output = self.W_o(context)
        
        if return_attention:
            return output, attn_weights
        return output, None


class FeedForward(nn.Module):
    """前馈网络"""
    def __init__(self, d_model: int, d_ff: int = None, dropout: float = 0.1):
        super().__init__()
        d_ff = d_ff or d_model * 4
        self.net = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
            nn.Dropout(dropout)
        )
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class TransformerEncoderLayer(nn.Module):
    """Transformer 编码器层"""
    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.1):
        super().__init__()
        self.self_attn = MultiHeadSelfAttention(d_model, n_heads, dropout)
        self.ffn = FeedForward(d_model, dropout=dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, x: torch.Tensor, return_attention: bool = False):
        residual = x
        x = self.norm1(x)
        attn_out, attn_weights = self.self_attn(x, return_attention=return_attention)
        x = residual + self.dropout(attn_out)
        
        residual = x
        x = self.norm2(x)
        x = residual + self.ffn(x)
        
        return x, attn_weights


class ImprovedStyleRotationTransformer(nn.Module):
    """
    改进版风格轮动 Transformer
    
    改进：
    1. CLS token 用于时序聚合
    2. 更深的输出头
    3. 更好的初始化
    """
    
    def __init__(self, input_dim: int, d_model: int = 128, n_heads: int = 8,
                 n_layers: int = 3, dropout: float = 0.15, max_seq_len: int = 150,
                 output_dim: int = None):
        super().__init__()
        
        self.input_dim = input_dim
        self.d_model = d_model
        self.output_dim = output_dim or input_dim
        
        # 输入投影
        self.input_projection = nn.Linear(input_dim, d_model)
        
        # 位置编码
        self.pos_encoder = PositionalEncoding(d_model, max_seq_len, dropout)
        
        # CLS token
        self.cls_token = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        
        # Transformer 编码器
        self.encoder_layers = nn.ModuleList([
            TransformerEncoderLayer(d_model, n_heads, dropout)
            for _ in range(n_layers)
        ])
        
        self.final_norm = nn.LayerNorm(d_model)
        
        # 更深的输出头，输出维度为 self.output_dim（目标聚类数）
        self.regression_head = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model // 2, self.output_dim)
        )
        
        self._init_weights()
        
    def _init_weights(self):
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)
                
    def forward(self, x: torch.Tensor, return_attention: bool = False):
        batch_size = x.size(0)
        
        x = self.input_projection(x)
        
        # 添加 CLS token
        cls_tokens = self.cls_token.expand(batch_size, -1, -1)
        x = torch.cat([cls_tokens, x], dim=1)
        
        x = self.pos_encoder(x)
        
        attention_weights = []
        for layer in self.encoder_layers:
            x, attn = layer(x, return_attention=return_attention)
            if return_attention and attn is not None:
                attention_weights.append(attn)
        
        x = self.final_norm(x)
        
        # 使用 CLS token 的输出
        cls_output = x[:, 0, :]
        predictions = self.regression_head(cls_output)
        
        if return_attention:
            final_attn = attention_weights[-1] if attention_weights else None
            return predictions, final_attn
        return predictions, None


class TimeSeriesDataset(Dataset):
    """时序数据集"""
    def __init__(self, X: np.ndarray, y: np.ndarray):
        self.X = torch.FloatTensor(X)
        self.y = torch.FloatTensor(y)
        
    def __len__(self) -> int:
        return len(self.y)
    
    def __getitem__(self, idx: int):
        return self.X[idx], self.y[idx]

class Visualizer:
    """可视化系统"""
    
    CN_LABELS = {
        'Size': '市值', 'Value': '估值', 'Quality': '盈利',
        'Growth': '成长', 'Momentum': '动量', 'Volatility': '波动'
    }
    
    @staticmethod
    def plot_k_optimization(k_range: List[int], sil_scores: List[float], 
                            best_k: int, cluster_metrics: Dict = None):
        """K值优化图（增强版）"""
        fig, axes = plt.subplots(1, 2 if cluster_metrics else 1, figsize=(14 if cluster_metrics else 10, 5))
        
        if cluster_metrics:
            ax1, ax2 = axes
        else:
            ax1 = axes
        
        # 轮廓系数图
        ax1.plot(k_range, sil_scores, 'o-', color='#2196F3', lw=2.5, markersize=10)
        ax1.axvline(best_k, color='#d62728', ls='--', lw=2, label=f'最优 K = {best_k}')
        ax1.fill_between(k_range, sil_scores, alpha=0.2, color='#2196F3')
        
        best_idx = k_range.index(best_k)
        ax1.scatter([best_k], [sil_scores[best_idx]], s=200, c='#d62728', zorder=5)
        
        ax1.set_title("【聚类优化】Silhouette Score", fontsize=14, fontweight='bold')
        ax1.set_xlabel("聚类数 K", fontsize=12)
        ax1.set_ylabel("轮廓系数", fontsize=12)
        ax1.legend(fontsize=11)
        ax1.grid(True, alpha=0.3)
        
        # 如果有详细指标，显示综合评分
        if cluster_metrics:
            metrics_names = ['silhouette', 'inter_distance', 'balance', 'factor_distinctiveness']
            for metric_name in metrics_names:
                values = [cluster_metrics[k].get(metric_name, 0) for k in k_range]
                if metric_name == 'inter_distance':
                    values = [v / 5 for v in values]  # 归一化
                ax2.plot(k_range, values, 'o-', label=metric_name, lw=1.5, markersize=6)
            
            ax2.axvline(best_k, color='#d62728', ls='--', lw=2)
            ax2.set_title("【综合指标】聚类质量评估", fontsize=14, fontweight='bold')
            ax2.set_xlabel("聚类数 K", fontsize=12)
            ax2.set_ylabel("指标值", fontsize=12)
            ax2.legend(loc='best', fontsize=9)
            ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()
    
    @staticmethod
    def plot_cluster_biplot(X_pca: np.ndarray, labels: np.ndarray, 
                           pca_model: PCA, factor_names: List[str],
                           style_names: List[str] = None, date_str: str = ""):
        """PCA Biplot"""
        if X_pca.shape[1] < 2:
            return
            
        fig, ax = plt.subplots(figsize=(12, 10))
        unique_labels = np.unique(labels)
        cmap = plt.get_cmap('tab10')
        
        for i, label in enumerate(unique_labels):
            mask = labels == label
            name = style_names[label] if style_names and label < len(style_names) else f'板块 {label}'
            ax.scatter(X_pca[mask, 0], X_pca[mask, 1], 
                      c=[cmap(i)], alpha=0.6, s=50, label=name)
        
        # 特征箭头
        loadings = pca_model.components_.T
        scale = np.max(np.abs(X_pca[:, :2])) * 0.8
        cn_names = [Visualizer.CN_LABELS.get(f, f) for f in factor_names]
        
        for i, cn_name in enumerate(cn_names):
            if i < loadings.shape[0]:
                v = loadings[i, :2]
                ax.arrow(0, 0, v[0]*scale, v[1]*scale,
                        color='darkred', alpha=0.9, width=0.02,
                        head_width=0.1, head_length=0.05, zorder=10)
                ax.text(v[0]*scale*1.15, v[1]*scale*1.15, cn_name,
                       color='darkred', fontweight='bold', fontsize=12)
        
        ax.set_xlabel(f'PC1 ({pca_model.explained_variance_ratio_[0]:.1%})', fontsize=12)
        ax.set_ylabel(f'PC2 ({pca_model.explained_variance_ratio_[1]:.1%})', fontsize=12)
        title = f'【风格聚类】PCA Biplot'
        if date_str:
            title += f' ({date_str})'
        ax.set_title(title, fontsize=14, fontweight='bold')
        ax.legend(title="风格类型", loc='upper right', framealpha=0.9)
        ax.axhline(0, color='gray', lw=0.5, ls='--')
        ax.axvline(0, color='gray', lw=0.5, ls='--')
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.show()
    
    @staticmethod
    def plot_style_radar(norm_profile: pd.DataFrame, style_names: List[str],
                        best_cluster: int = None):
        """风格雷达图"""
        categories = [Visualizer.CN_LABELS.get(c, c) for c in norm_profile.columns]
        n_clusters = len(norm_profile)
        
        angles = np.linspace(0, 2*np.pi, len(categories), endpoint=False).tolist()
        angles += angles[:1]
        
        fig, ax = plt.subplots(figsize=(10, 10), subplot_kw=dict(projection='polar'))
        cmap = plt.get_cmap("tab10")
        
        for k in range(n_clusters):
            values = norm_profile.iloc[k].values.tolist()
            values += values[:1]
            
            is_best = (k == best_cluster) if best_cluster is not None else False
            lw = 3.5 if is_best else 1.5
            alpha_fill = 0.25 if is_best else 0.05
            
            label = style_names[k] if k < len(style_names) else f"板块 {k}"
            if is_best:
                label += " ★"
            
            ax.plot(angles, values, linewidth=lw, label=label, color=cmap(k))
            ax.fill(angles, values, color=cmap(k), alpha=alpha_fill)
        
        ax.set_xticks(angles[:-1])
        ax.set_xticklabels(categories, fontsize=11)
        ax.set_title('【风格画像】Style Profiles', fontsize=14, fontweight='bold', y=1.1)
        ax.legend(loc='upper right', bbox_to_anchor=(1.35, 1.1))
        plt.tight_layout()
        plt.show()
    
    @staticmethod
    def plot_training_curve(loss_history: List[float]):
        """训练曲线"""
        fig, ax = plt.subplots(figsize=(10, 5))
        epochs = range(1, len(loss_history) + 1)
        ax.plot(epochs, loss_history, color='purple', lw=2, marker='o', markersize=3)
        
        # 添加移动平均
        if len(loss_history) > 10:
            ma = pd.Series(loss_history).rolling(window=10).mean()
            ax.plot(epochs, ma, color='orange', lw=2, label='MA(10)')
        
        ax.set_xlabel('Epoch', fontsize=12)
        ax.set_ylabel('MSE Loss', fontsize=12)
        ax.set_title('【训练曲线】Transformer Training Loss', fontsize=14, fontweight='bold')
        ax.grid(True, alpha=0.3)
        if len(loss_history) > 10:
            ax.legend()
        plt.tight_layout()
        plt.show()
    
    @staticmethod
    def plot_model_inference_slice(inputs: np.ndarray, attn_weights: np.ndarray,
                                   output_probs: np.ndarray, cluster_labels: List[str]):
        """模型推理切片可视化"""
        fig = plt.figure(figsize=(16, 10))
        gs = gridspec.GridSpec(2, 3, figure=fig)
        
        n_features = inputs.shape[1] if len(inputs.shape) > 1 else 1
        cmap = plt.get_cmap('tab10')
        
        # 图1: 输入序列
        ax1 = fig.add_subplot(gs[0, 0])
        for i in range(n_features):
            label = cluster_labels[i] if i < len(cluster_labels) else f'板块{i}'
            ax1.plot(inputs[:, i] if len(inputs.shape) > 1 else inputs, 
                    label=label, color=cmap(i), lw=1.5, alpha=0.8)
        ax1.set_title('输入：历史收益率序列', fontsize=13, fontweight='bold')
        ax1.set_xlabel('时间步', fontsize=11)
        ax1.set_ylabel('日收益率', fontsize=11)
        ax1.legend(loc='upper left', fontsize=8)
        ax1.grid(True, alpha=0.3)
        
        # 图2: 累计收益
        ax2 = fig.add_subplot(gs[0, 1])
        if len(inputs.shape) > 1:
            cum_returns = (1 + inputs).cumprod(axis=0) - 1
            for i in range(n_features):
                label = cluster_labels[i] if i < len(cluster_labels) else f'板块{i}'
                ax2.plot(cum_returns[:, i], label=label, color=cmap(i), lw=1.5, alpha=0.8)
        ax2.set_title('累计收益率', fontsize=13, fontweight='bold')
        ax2.set_xlabel('时间步', fontsize=11)
        ax2.set_ylabel('累计收益', fontsize=11)
        ax2.legend(loc='upper left', fontsize=8)
        ax2.grid(True, alpha=0.3)
        
        # 图3: 注意力热力图
        ax3 = fig.add_subplot(gs[0, 2])
        if attn_weights is not None:
            if len(attn_weights.shape) == 3:
                attn_display = attn_weights.mean(axis=0)
            else:
                attn_display = attn_weights
            im = ax3.imshow(attn_display, cmap='Reds', aspect='auto')
            ax3.set_title('注意力权重', fontsize=13, fontweight='bold')
            ax3.set_xlabel('Key位置', fontsize=11)
            ax3.set_ylabel('Query位置', fontsize=11)
            plt.colorbar(im, ax=ax3, shrink=0.6)
        else:
            ax3.text(0.5, 0.5, '无注意力数据', ha='center', va='center', fontsize=14)
            ax3.set_title('注意力权重', fontsize=13, fontweight='bold')
        
        # 图4: 预测输出
        ax4 = fig.add_subplot(gs[1, :2])
        best_idx = np.argmax(output_probs)
        colors = ['#d62728' if i == best_idx else 'steelblue' for i in range(len(output_probs))]
        bars = ax4.bar(range(len(output_probs)), output_probs, color=colors, alpha=0.7)
        ax4.set_title('预测输出：各板块预期收益', fontsize=13, fontweight='bold')
        ax4.set_xticks(range(len(output_probs)))
        ax4.set_xticklabels(cluster_labels[:len(output_probs)], rotation=30, ha='right')
        ax4.set_ylabel('预测收益率', fontsize=11)
        ax4.grid(True, alpha=0.3, axis='y')
        
        for bar in bars:
            height = bar.get_height()
            ax4.text(bar.get_x() + bar.get_width()/2, height,
                    f'{height:.2%}', ha='center', va='bottom', fontsize=9)
        
        # 图5: 预测概率分布（Softmax）
        ax5 = fig.add_subplot(gs[1, 2])
        probs = np.exp(output_probs) / np.sum(np.exp(output_probs))
        colors = ['#d62728' if i == best_idx else 'steelblue' for i in range(len(probs))]
        ax5.pie(probs, labels=cluster_labels[:len(probs)], autopct='%1.1f%%', 
                colors=colors, startangle=90)
        ax5.set_title('预测概率分布', fontsize=13, fontweight='bold')
        
        plt.suptitle('【模型推理过程】', fontsize=16, fontweight='bold', y=1.02)
        plt.tight_layout()
        plt.show()
    
    @staticmethod
    def plot_comprehensive_dashboard(strat_nav: List[float], bench_nav: List[float],
                                     dates: List, positions_history: List,
                                     style_names: List[str], norm_profile: pd.DataFrame,
                                     best_cluster: int, last_pred: np.ndarray):
        """综合仪表盘"""
        fig = plt.figure(figsize=(20, 14))
        gs = gridspec.GridSpec(3, 3, figure=fig, height_ratios=[1.2, 1, 1])
        
        # 数据准备
        strat_nav = np.array(strat_nav)
        bench_nav = np.array(bench_nav)
        
        plot_dates = pd.to_datetime(dates[:len(strat_nav)])
        df_perf = pd.DataFrame({
            'Strategy': strat_nav[:len(plot_dates)],
            'Benchmark': bench_nav[:len(plot_dates)]
        }, index=plot_dates)
        
        df_perf['Strat_Ret'] = df_perf['Strategy'].pct_change().fillna(0)
        df_perf['Bench_Ret'] = df_perf['Benchmark'].pct_change().fillna(0)
        
        # 计算指标
        total_ret = (strat_nav[-1] - 1) * 100
        bench_ret = (bench_nav[-1] - 1) * 100
        excess_ret = total_ret - bench_ret
        
        daily_ret = df_perf['Strat_Ret'].values
        sharpe = np.mean(daily_ret) / (np.std(daily_ret) + 1e-8) * np.sqrt(252)
        
        running_max = np.maximum.accumulate(strat_nav)
        drawdown = (strat_nav - running_max) / running_max
        max_dd = np.min(drawdown) * 100
        
        # 图1: 净值曲线
        ax_nav = fig.add_subplot(gs[0, :2])
        ax_nav.plot(df_perf.index, df_perf['Strategy'], lw=2.5, color='#d62728', label='策略')
        ax_nav.plot(df_perf.index, df_perf['Benchmark'], lw=2, color='gray', alpha=0.7, label='基准')
        ax_nav.fill_between(df_perf.index, df_perf['Strategy'], df_perf['Benchmark'],
                           where=(df_perf['Strategy'] > df_perf['Benchmark']),
                           color='green', alpha=0.2, label='超额收益')
        ax_nav.fill_between(df_perf.index, df_perf['Strategy'], df_perf['Benchmark'],
                           where=(df_perf['Strategy'] <= df_perf['Benchmark']),
                           color='red', alpha=0.2)
        
        ax_nav.set_title(f'策略净值曲线 | 累计: {total_ret:.1f}% | 超额: {excess_ret:.1f}% | Sharpe: {sharpe:.2f} | MaxDD: {max_dd:.1f}%',
                        fontsize=14, fontweight='bold')
        ax_nav.legend(loc='upper left', fontsize=10)
        ax_nav.grid(True, alpha=0.3)
        ax_nav.set_ylabel('净值', fontsize=12)
        
        # 图2: 风格雷达图
        ax_radar = fig.add_subplot(gs[0, 2], projection='polar')
        categories = [Visualizer.CN_LABELS.get(c, c) for c in norm_profile.columns]
        angles = np.linspace(0, 2*np.pi, len(categories), endpoint=False).tolist()
        angles += angles[:1]
        cmap = plt.get_cmap('tab10')
        
        for k in range(len(norm_profile)):
            values = norm_profile.iloc[k].values.tolist()
            values += values[:1]
            is_best = (k == best_cluster)
            lw = 3.5 if is_best else 1.2
            label = style_names[k] if k < len(style_names) else f"板块{k}"
            ax_radar.plot(angles, values, lw=lw, label=label, color=cmap(k))
            ax_radar.fill(angles, values, color=cmap(k), alpha=0.25 if is_best else 0.03)
        
        ax_radar.set_xticks(angles[:-1])
        ax_radar.set_xticklabels(categories, fontsize=10)
        best_name = style_names[best_cluster] if best_cluster < len(style_names) else f"板块{best_cluster}"
        ax_radar.set_title(f'风格画像 (推荐: {best_name})', fontsize=12, fontweight='bold', y=1.1)
        ax_radar.legend(loc='upper right', bbox_to_anchor=(1.35, 1.0), fontsize=9)
        
        # 图3: 收益分布
        ax_kde = fig.add_subplot(gs[1, 0])
        sns.kdeplot(data=df_perf['Strat_Ret'], ax=ax_kde, fill=True, color='#d62728', alpha=0.3, label='策略')
        sns.kdeplot(data=df_perf['Bench_Ret'], ax=ax_kde, fill=True, color='gray', alpha=0.3, label='基准')
        ax_kde.axvline(0, color='black', lw=0.8, ls='--')
        ax_kde.set_title("收益率分布", fontsize=13, fontweight='bold')
        ax_kde.set_xlabel("日收益率")
        ax_kde.legend()
        
        # 图4: 预测概率
        ax_pred = fig.add_subplot(gs[1, 1])
        display_data = np.exp(last_pred) / np.sum(np.exp(last_pred))
        colors = ['lightgray'] * len(display_data)
        if best_cluster < len(colors):
            colors[best_cluster] = '#d62728'
        bars = ax_pred.bar(range(len(display_data)), display_data, color=colors)
        ax_pred.set_title(f'T+{CONFIG.predict_horizon}日预测概率', fontsize=13, fontweight='bold')
        ax_pred.set_xticks(range(len(display_data)))
        display_names = [style_names[i] if i < len(style_names) else f"板块{i}" for i in range(len(display_data))]
        ax_pred.set_xticklabels(display_names, rotation=30, ha='right', fontsize=9)
        
        for bar in bars:
            height = bar.get_height()
            ax_pred.text(bar.get_x() + bar.get_width()/2., height,
                        f'{height:.1%}', ha='center', va='bottom', fontsize=9)
        
        # 图5: 超额收益
        ax_alpha = fig.add_subplot(gs[1, 2])
        alpha_curve = (df_perf['Strategy'] / df_perf['Benchmark'] - 1) * 100
        ax_alpha.fill_between(alpha_curve.index, alpha_curve, 0, where=(alpha_curve >= 0), color='green', alpha=0.3)
        ax_alpha.fill_between(alpha_curve.index, alpha_curve, 0, where=(alpha_curve < 0), color='red', alpha=0.3)
        ax_alpha.plot(alpha_curve.index, alpha_curve, color='darkblue', lw=1.5)
        ax_alpha.axhline(0, color='black', lw=0.8, ls='--')
        ax_alpha.set_title("累计超额收益 (%)", fontsize=13, fontweight='bold')
        ax_alpha.grid(True, alpha=0.3)
        
        # 图6: 风格配置热力图
        ax_heat = fig.add_subplot(gs[2, :2])
        pos_len = min(len(positions_history), len(dates))
        
        if positions_history and len(positions_history) > 0:
            n_cols = len(positions_history[0]) if hasattr(positions_history[0], '__len__') else 1
            col_names = [style_names[i] if i < len(style_names) else f"板块{i}" for i in range(n_cols)]
            pos_df = pd.DataFrame(positions_history[:pos_len], 
                                  index=pd.to_datetime(dates[:pos_len]), 
                                  columns=col_names).T
            pos_weekly = pos_df.T.resample('W').last().T.fillna(0)
            sns.heatmap(pos_weekly, ax=ax_heat, cmap="YlOrRd", cbar=True, 
                       yticklabels=True, xticklabels=20)
        ax_heat.set_title("风格配置历史", fontsize=13, fontweight='bold', pad=10)
        ax_heat.set_ylabel("风格板块")
        
        # 图7: 月度收益
        ax_cal = fig.add_subplot(gs[2, 2])
        monthly = df_perf['Strategy'].resample('M').last().pct_change().fillna(0)
        m_table = monthly.to_frame()
        m_table['Year'] = m_table.index.year
        m_table['Month'] = m_table.index.month
        pivot = m_table.pivot(index='Year', columns='Month', values='Strategy')
        sns.heatmap(pivot, ax=ax_cal, annot=True, fmt=".1%", cmap="RdYlGn", 
                   center=0, cbar_kws={'label': '月收益率'})
        ax_cal.set_title("月度收益", fontsize=13, fontweight='bold')
        
        plt.suptitle("【改进版】风格轮动策略 - 综合仪表盘", fontsize=18, fontweight='bold', y=1.01)
        plt.tight_layout()
        plt.show()


def main(start_date: Optional[str] = None, end_date: Optional[str] = None):
    """
    主函数
    
    Args:
        start_date: 分析起始日期，格式: 'YYYYMMDD' 或 'YYYY-MM-DD'，None表示使用数据最早日期
        end_date: 分析结束日期，格式: 'YYYYMMDD' 或 'YYYY-MM-DD'，None表示使用数据最新日期
    """
    # 【新增】更新配置中的时间段设置
    global CONFIG
    if start_date is not None:
        CONFIG.start_date = start_date
    if end_date is not None:
        CONFIG.end_date = end_date
    
    # 打印配置
    CONFIG.print_config()
    
    # 初始化
    data_loader = LocalDataLoader(CONFIG.data_dir)
    cluster_engine = ImprovedClusterEngine(CONFIG)
    feature_builder = MultiScaleFeatureBuilder(CONFIG)
    visualizer = Visualizer()
    
    # ========== Step 1: 加载数据 ==========
    print("\n【Step 1】加载本地数据...")
    if not data_loader.load_all():
        return
    
    # 【新增】根据时间段过滤数据
    normalized_start = CONFIG.get_normalized_start_date()
    normalized_end = CONFIG.get_normalized_end_date()
    
    if normalized_start or normalized_end:
        print(f"\n  应用时间段过滤...")
        df_ret_all, all_dates = data_loader.filter_by_date_range(normalized_start, normalized_end)
    else:
        df_ret_all = data_loader.returns_matrix
        all_dates = sorted(df_ret_all.index.tolist())
    
    tickers = data_loader.get_tickers()
    
    print(f"  数据范围: {all_dates[0]} ~ {all_dates[-1]}")
    print(f"  交易日数: {len(all_dates)}")
    
    # 【新增】检查数据是否足够
    min_required_days = CONFIG.lookback + CONFIG.predict_horizon + 50
    if len(all_dates) < min_required_days:
        print(f"✗ 错误：数据量不足。需要至少 {min_required_days} 个交易日，当前只有 {len(all_dates)} 天")
        print(f"  建议：扩大时间范围或减小 lookback/predict_horizon 参数")
        return
    
    # ========== Step 2: 随机森林分类与K值优化 ==========
    print("\n【Step 2】执行随机森林分类与K值优化...")
    
    factor_dates = sorted(data_loader.factors_dict.keys())
    latest_date = all_dates[-1]
    
    valid_tickers = df_ret_all.iloc[-1][df_ret_all.iloc[-1] != 0].index.tolist()
    print(f"  有效股票: {len(valid_tickers)} 只")
    
    if len(valid_tickers) > 1500:
        random.seed(42)
        valid_tickers = random.sample(valid_tickers, 1500)
    
    df_factors_latest = data_loader.get_factor_snapshot(latest_date)
    
    if df_factors_latest is None:
        if factor_dates:
            df_factors_latest = data_loader.factors_dict[factor_dates[-1]].copy()
    
    if df_factors_latest is None:
        print("✗ 无法获取因子数据")
        return
    
    # 匹配股票代码
    factor_tickers = df_factors_latest['ticker'].tolist()
    ticker_mapping = data_loader.get_matching_tickers(factor_tickers, valid_tickers)
    
    if len(ticker_mapping) < 50:
        direct_match = df_factors_latest[df_factors_latest['ticker'].isin(valid_tickers)]
        if len(direct_match) >= 50:
            df_factors_latest = direct_match
        else:
            matched_factor_tickers = list(ticker_mapping.keys())
            df_factors_latest = df_factors_latest[df_factors_latest['ticker'].isin(matched_factor_tickers)]
            df_factors_latest['ticker'] = df_factors_latest['ticker'].map(ticker_mapping)
    else:
        matched_factor_tickers = list(ticker_mapping.keys())
        df_factors_latest = df_factors_latest[df_factors_latest['ticker'].isin(matched_factor_tickers)]
        df_factors_latest['ticker'] = df_factors_latest['ticker'].map(ticker_mapping)
    
    print(f"  匹配股票: {len(df_factors_latest)} 只")
    
    if len(df_factors_latest) < 50:
        print(f"✗ 因子数据不足50条")
        return
    
    # 【改进】计算因子权重
    if CONFIG.use_weighted_clustering:
        print("\n  计算因子重要性权重...")
        cluster_engine.compute_factor_weights(df_factors_latest)
    
    df_factors_latest, X_combined = cluster_engine.prepare_features(df_factors_latest)
    
    # 【改进】综合K值优化
    best_k, k_range, sil_scores = cluster_engine.optimize_k(X_combined, df_factors_latest)
    
    # 可视化K值优化
    visualizer.plot_k_optimization(k_range, sil_scores, best_k, cluster_engine.cluster_quality_metrics)
    
    # 执行分类
    labels, X_scaled = cluster_engine.run_clustering(X_combined, k=best_k)
    df_factors_latest['cluster'] = labels
    
    # 【新增】可视化随机森林特征重要性
    cluster_engine.plot_feature_importance()
    
    # 获取风格画像
    norm_profile, raw_profile = cluster_engine.get_cluster_profile(df_factors_latest)
    
    # ========== Step 3: 自动风格识别 ==========
    print("\n【Step 3】自动风格识别（改进版）...")
    style_recognizer = ImprovedStyleRecognizer(cluster_engine.factor_cols)
    style_info = style_recognizer.fit(norm_profile)
    style_names = style_recognizer.get_style_names()
    
    print("  识别到的风格:")
    for cid, info in style_info.items():
        print(f"    - 板块 {cid}: 【{info['name']}】 - {info['description']}")
    
    # 可视化
    visualizer.plot_cluster_biplot(
        cluster_engine.X_pca, labels, cluster_engine.pca,
        cluster_engine.factor_cols, style_names, str(latest_date)
    )
    visualizer.plot_style_radar(norm_profile, style_names)
    
    # 使用增强版可视化
    PCAVisualizer.plot_pca_loadings_heatmap(cluster_engine.pca, cluster_engine.factor_cols)
    PCAVisualizer.plot_explained_variance(cluster_engine.pca)
    
    # ========== Step 4: 滚动构建风格指数 ==========
    print(f"\n【Step 4】滚动构建风格指数...")
    
    rebalance_dates = all_dates[::CONFIG.rebalance_freq]
    
    if len(rebalance_dates) < 2:
        print("错误：调仓日期不足")
        return
    
    cluster_ret_history = []
    period_allocations = {}
    
    for i in range(len(rebalance_dates) - 1):
        curr_date = rebalance_dates[i]
        next_date = rebalance_dates[i + 1]
        
        # 筛选有效股票
        valid_tk = []
        for ticker in tickers:
            if ticker in df_ret_all.columns:
                if curr_date in df_ret_all.index:
                    val = df_ret_all.loc[curr_date, ticker]
                    if not np.isnan(val):
                        valid_tk.append(ticker)
        
        if len(valid_tk) < 30:
            continue
            
        if len(valid_tk) > 1500:
            random.seed(42)
            valid_tk = random.sample(valid_tk, 1500)
        
        # 获取因子并聚类
        df_factors = data_loader.get_factor_snapshot(curr_date)
        if df_factors is None:
            continue
            
        df_factors = df_factors[df_factors['ticker'].isin(valid_tk)]
        if len(df_factors) < 30:
            continue
        
        X_feat = df_factors[cluster_engine.factor_cols].values
        X_feat = np.nan_to_num(X_feat, nan=0.0)
        X_scaled_temp = cluster_engine.scaler.fit_transform(X_feat)
        
        # 【修改】使用随机森林进行分类
        # 首先用KMeans生成初始标签
        kmeans_temp = KMeans(n_clusters=best_k, random_state=42, n_init=10)
        initial_labels = kmeans_temp.fit_predict(X_scaled_temp)
        
        # 然后用随机森林学习和预测
        rf_temp = RandomForestClassifier(
            n_estimators=CONFIG.rf_n_estimators,
            max_depth=CONFIG.rf_max_depth,
            min_samples_split=CONFIG.rf_min_samples_split,
            min_samples_leaf=CONFIG.rf_min_samples_leaf,
            random_state=42,
            n_jobs=-1
        )
        rf_temp.fit(X_scaled_temp, initial_labels)
        raw_labels = rf_temp.predict(X_scaled_temp)
        
        mapping = cluster_engine.align_clusters(rf_temp, X_scaled_temp)
        aligned_labels = np.array([mapping[l] for l in raw_labels])
        
        stock_cluster = pd.Series(aligned_labels, index=df_factors['ticker'])
        period_allocations[curr_date] = stock_cluster
        
        # 计算板块收益
        period_dates = [d for d in all_dates if d > curr_date and d <= next_date]
        if not period_dates:
            continue
        
        available_tickers = [t for t in df_factors['ticker'] if t in df_ret_all.columns]
        period_ret_df = df_ret_all.loc[period_dates, available_tickers]
        
        period_cluster_curve = pd.DataFrame(index=period_dates, columns=range(best_k))
        for cid in range(best_k):
            c_stocks = stock_cluster[stock_cluster == cid].index
            c_stocks = [s for s in c_stocks if s in period_ret_df.columns]
            if len(c_stocks) > 0:
                period_cluster_curve[cid] = period_ret_df[c_stocks].mean(axis=1)
            else:
                period_cluster_curve[cid] = 0.0
                
        cluster_ret_history.append(period_cluster_curve)
        
        if i % 5 == 0:
            print(f"  -> 进度 {i+1}/{len(rebalance_dates)-1}: {curr_date}")
    
    if not cluster_ret_history:
        print("【错误】未能构建风格指数")
        return
    
    df_index = pd.concat(cluster_ret_history).sort_index().fillna(0.0).astype(float)
    print(f"【完成】风格指数: {df_index.shape}")
    
    # 绘制风格指数
    fig, ax = plt.subplots(figsize=(12, 6))
    cum_index = (1 + df_index).cumprod()
    for col in cum_index.columns:
        label = style_names[col] if col < len(style_names) else f"板块 {col}"
        ax.plot(cum_index.index, cum_index[col], label=label, lw=1.5)
    ax.set_title("风格板块累计收益", fontsize=14, fontweight='bold')
    ax.legend(title='风格类型', loc='upper left')
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()
    
    # ========== Step 5: 构建训练数据集（改进版）==========
    print(f"\n【Step 5】构建训练数据集（改进版）...")
    
    if CONFIG.use_multiscale:
        print(f"  使用多尺度特征: {list(feature_builder.scales.keys())}")
        X_data, y_data, valid_dates = feature_builder.build_multiscale_features(df_index)
        
        # 多尺度特征需要 reshape 为序列格式
        n_scales = len(feature_builder.scales)
        n_features_per_scale = 5  # cum_return, std, sharpe, max_dd, momentum
        n_features_total = X_data.shape[1]
        
        # Reshape: [batch, features] -> [batch, scales * features_per_cluster, clusters]
        # 简化处理：将其作为单步特征输入
        X_data = X_data.reshape(len(X_data), 1, -1)
        
        print(f"  -> 特征维度: {X_data.shape}")
    else:
        print(f"  使用 {CONFIG.lookback} 天窗口")
        X_data, y_data, valid_dates = feature_builder.build_sequential_data(df_index, CONFIG.lookback)
        print(f"  -> 序列长度: {X_data.shape[1]}, 聚类数: {X_data.shape[2]}")
    
    # 数据增强
    if CONFIG.use_augmentation and not CONFIG.use_multiscale:
        print(f"  应用数据增强 (noise={CONFIG.noise_level}, n={CONFIG.n_augments})...")
        X_aug, y_aug = DataAugmentation.noise_injection(
            X_data, y_data, CONFIG.noise_level, CONFIG.n_augments
        )
        print(f"  -> 增强后样本数: {len(X_aug)} (原: {len(X_data)})")
    else:
        X_aug, y_aug = X_data, y_data
    
    # 【修复】训练集/测试集切分逻辑
    # 原问题: 数据增强后的切分索引与原始数据不匹配
    split = int(len(X_data) * 0.8)
    
    if CONFIG.use_augmentation and not CONFIG.use_multiscale:
        # 数据增强时，augmented数据是原始数据的 (1 + n_augments) 倍
        # 训练集使用增强后的数据，测试集使用原始数据（不增强）
        aug_ratio = 1 + CONFIG.n_augments
        aug_split = split * aug_ratio
        X_train = X_aug[:aug_split]
        y_train = y_aug[:aug_split]
    else:
        X_train = X_aug[:split]
        y_train = y_aug[:split]
    
    X_test = X_data[split:]  # 测试集始终使用原始数据
    y_test = y_data[split:]
    test_dates = valid_dates[split:]
    
    print(f"  -> 训练集: {len(X_train)}, 测试集: {len(X_test)}")
    
    # ========== Step 6: 模型训练 ==========
    print(f"\n【Step 6】启动改进版 Transformer 训练...")
    
    train_loader = DataLoader(TimeSeriesDataset(X_train, y_train), 
                              batch_size=CONFIG.batch_size, shuffle=True)
    
    # 确定输入维度
    if CONFIG.use_multiscale:
        input_dim = X_train.shape[2]
        max_seq_len = X_train.shape[1]
    else:
        input_dim = best_k
        max_seq_len = CONFIG.lookback
    
    model = ImprovedStyleRotationTransformer(
        input_dim=input_dim,
        d_model=CONFIG.d_model,
        n_heads=CONFIG.n_heads,
        n_layers=CONFIG.n_layers,
        dropout=CONFIG.dropout,
        max_seq_len=max_seq_len + 10,
        output_dim=best_k
    ).to(CONFIG.device)
    
    optimizer = torch.optim.AdamW(model.parameters(), lr=CONFIG.lr, weight_decay=1e-4)
    
    # 学习率调度（带预热）
    def lr_lambda(epoch):
        if epoch < CONFIG.warmup_epochs:
            return (epoch + 1) / CONFIG.warmup_epochs
        return 0.5 * (1 + math.cos(math.pi * (epoch - CONFIG.warmup_epochs) / (CONFIG.epochs - CONFIG.warmup_epochs)))
    
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    criterion = nn.MSELoss()
    
    loss_history = []
    model.train()
    
    for epoch in range(CONFIG.epochs):
        epoch_loss = 0
        for bx, by in train_loader:
            bx, by = bx.to(CONFIG.device), by.to(CONFIG.device)
            optimizer.zero_grad()
            
            pred, _ = model(bx, return_attention=False)
            # 检查维度一致性，便于定位问题
            if pred.dim() == 1:
                pred = pred.unsqueeze(0)
            if pred.size() != by.size():
                raise RuntimeError(f"Prediction and target size mismatch: pred={pred.size()}, by={by.size()}. Model.output_dim={getattr(model,'output_dim',None)}")
            loss = criterion(pred, by)
            loss.backward()
            
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            epoch_loss += loss.item()
        
        scheduler.step()
        avg_loss = epoch_loss / len(train_loader)
        loss_history.append(avg_loss)
        
        if (epoch + 1) % 10 == 0:
            current_lr = scheduler.get_last_lr()[0]
            print(f"  -> Epoch {epoch+1:03d} | MSE: {avg_loss:.6f} | LR: {current_lr:.6f}")
    
    # 可视化训练曲线
    visualizer.plot_training_curve(loss_history)
    
    # ========== Step 7: 推理与决策 ==========
    print("\n【Step 7】执行样本外预测...")
    
    model.eval()
    test_tensor = torch.FloatTensor(X_test).to(CONFIG.device)
    
    with torch.no_grad():
        preds, attn_weights = model(test_tensor, return_attention=True)
        preds = preds.cpu().numpy()
        if attn_weights is not None:
            attn_weights = attn_weights.cpu().numpy()
    
    # 可视化推理过程
    visualizer.plot_model_inference_slice(
        inputs=X_test[-1].squeeze() if CONFIG.use_multiscale else X_test[-1],
        attn_weights=attn_weights[-1] if attn_weights is not None else None,
        output_probs=preds[-1],
        cluster_labels=style_names
    )
    
    # 使用增强版可视化
    if attn_weights is not None:
        TransformerVisualizer.plot_attention_heatmap(attn_weights)
    TransformerVisualizer.plot_prediction_analysis(preds, y_test, style_names)
    
    # ========== Step 8: 回测 ==========
    print("\n【Step 8】执行策略回测...")
    
    strat_nav = [1.0]
    bench_nav = [1.0]
    positions_history = []
    current_holdings = []
    
    for t in range(len(preds)):
        curr_date = test_dates[t]
        
        valid_rebal_dates = [d for d in sorted(period_allocations.keys()) if d <= curr_date]
        if not valid_rebal_dates:
            strat_nav.append(strat_nav[-1])
            bench_nav.append(bench_nav[-1])
            positions_history.append(np.zeros(best_k))
            continue
        
        active_rebal_date = valid_rebal_dates[-1]
        current_cluster_mapping = period_allocations[active_rebal_date]
        
        try:
            today_idx_in_all = all_dates.index(curr_date)
            if today_idx_in_all + 1 >= len(all_dates):
                break
            next_date_real = all_dates[today_idx_in_all + 1]
            
            if next_date_real in df_ret_all.index:
                day_stock_ret = df_ret_all.loc[next_date_real]
            else:
                break
        except (ValueError, IndexError) as e:
            # 【修复】使用具体异常类型替代空 except
            print(f"  ⚠ 日期索引错误 @ {curr_date}: {e}")
            break
        
        is_signal_day = (t % CONFIG.predict_horizon == 0)
        plot_pos_vector = np.zeros(best_k)
        
        if is_signal_day:
            best_cluster_id = np.argmax(preds[t])
            best_cluster_prob = preds[t][best_cluster_id]
            plot_pos_vector[best_cluster_id] = 1.0
            
            if best_cluster_prob < CONFIG.min_pred_threshold:
                current_holdings = []
            else:
                sector_candidates = current_cluster_mapping[current_cluster_mapping == best_cluster_id].index.tolist()
                sector_candidates = [s for s in sector_candidates if s in df_ret_all.columns]
                
                if len(sector_candidates) > 0:
                    try:
                        lookback_start = max(0, today_idx_in_all - 20)
                        recent_dates = all_dates[lookback_start:today_idx_in_all + 1]
                        
                        sub_ret = df_ret_all.loc[recent_dates, sector_candidates]
                        cum_prod = (1 + sub_ret).cumprod()
                        momentum_scores = cum_prod.iloc[-1] - 1.0
                        
                        valid_candidates = momentum_scores[momentum_scores >= 0].sort_values(ascending=False)
                        
                        if len(valid_candidates) > 0:
                            top_n = min(len(valid_candidates), CONFIG.top_k_stocks)
                            best_stocks = valid_candidates.head(top_n).index.tolist()
                            current_holdings = best_stocks
                        else:
                            current_holdings = []
                    except (KeyError, IndexError) as e:
                        # 【修复】使用具体异常类型替代空 except
                        print(f"  ⚠ 动量计算错误 @ {curr_date}: {e}")
                        current_holdings = []
                else:
                    current_holdings = []
        else:
            if positions_history:
                plot_pos_vector = positions_history[-1]
        
        positions_history.append(plot_pos_vector)
        
        if current_holdings:
            actual_rets = day_stock_ret.reindex(current_holdings).fillna(0.0)
            port_day_ret = actual_rets.mean()
            cost = CONFIG.cost_rate if is_signal_day else 0.0
            strat_nav.append(strat_nav[-1] * (1 + port_day_ret - cost))
        else:
            strat_nav.append(strat_nav[-1])
        
        market_day_ret = day_stock_ret.mean()
        bench_nav.append(bench_nav[-1] * (1 + market_day_ret))
    
    valid_len = min(len(strat_nav), len(test_dates) + 1)
    strat_nav = strat_nav[:valid_len]
    bench_nav = bench_nav[:valid_len]
    positions_history = positions_history[:valid_len - 1]  # 【修复】positions_history 比 nav 少一个元素
    
    # ========== Step 9: 综合仪表盘 ==========
    print("\n【Step 9】生成综合仪表盘...")
    
    # 【修复】plot_dates 处理逻辑，避免重复和越界
    if len(test_dates) >= valid_len - 1:
        plot_dates = test_dates[:valid_len - 1]
    else:
        plot_dates = test_dates.copy()
    
    # 确保 plot_dates 长度与 strat_nav 匹配
    while len(plot_dates) < len(strat_nav):
        # 如果日期不够，填充最后一个日期（通常不会发生）
        plot_dates.append(plot_dates[-1] if plot_dates else all_dates[-1])
    
    last_pred = preds[-1] if len(preds) > 0 else np.zeros(best_k)
    best_next = np.argmax(last_pred)
    
    visualizer.plot_comprehensive_dashboard(
        strat_nav=strat_nav,
        bench_nav=bench_nav,
        dates=plot_dates,
        positions_history=positions_history,
        style_names=style_names,
        norm_profile=norm_profile,
        best_cluster=best_next,
        last_pred=last_pred
    )
    
    # ========== 最终输出 ==========
    print("\n" + "=" * 70)
    print("【策略总结】")
    print(f"  - 分析时段: {all_dates[0]} ~ {all_dates[-1]}")
    print(f"  - 累计收益: {(strat_nav[-1]-1)*100:.2f}%")
    print(f"  - 基准收益: {(bench_nav[-1]-1)*100:.2f}%")
    print(f"  - 超额收益: {((strat_nav[-1]/bench_nav[-1])-1)*100:.2f}%")
    max_dd = (min(np.array(strat_nav)/np.maximum.accumulate(strat_nav))-1)*100
    print(f"  - 最大回撤: {max_dd:.2f}%")
    best_style_name = style_names[best_next] if best_next < len(style_names) else f"板块 {best_next}"
    print(f"  - 下一交易日推荐: 【{best_style_name}】 (预测收益: {last_pred[best_next]:.2%})")
    print(f"  - 投资建议: {style_recognizer.get_investment_advice(best_next)}")
    print("=" * 70)


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='随机森林风格轮动策略分析器')
    parser.add_argument('--start', '-s', type=str, default=None,
                        help='起始日期 (格式: YYYYMMDD 或 YYYY-MM-DD)')
    parser.add_argument('--end', '-e', type=str, default=None,
                        help='结束日期 (格式: YYYYMMDD 或 YYYY-MM-DD)')
    
    args = parser.parse_args()
    
    main(start_date=args.start, end_date=args.end)