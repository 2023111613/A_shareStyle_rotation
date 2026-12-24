

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
import torch
import torch.nn as nn
from sklearn.decomposition import PCA
from typing import List, Dict, Optional, Tuple
import warnings

warnings.filterwarnings('ignore')
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Arial Unicode MS', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False


class PCAVisualizer:
    """PCA 深度可视化器"""
    
    CN_LABELS = {
        'Size': '市值', 'Value': '估值', 'Quality': '盈利',
        'Growth': '成长', 'Momentum': '动量', 'Volatility': '波动'
    }
    
    @staticmethod
    def plot_pca_loadings_heatmap(pca_model: PCA, feature_names: List[str], 
                                   n_components: int = None, figsize: Tuple = (12, 8)):

        if n_components is None:
            n_components = min(pca_model.n_components_, len(feature_names))
        
        # 获取载荷矩阵 (components_ 是 [n_components, n_features])
        loadings = pca_model.components_[:n_components, :len(feature_names)]
        
        # 转换为中文标签
        cn_names = [PCAVisualizer.CN_LABELS.get(f, f) for f in feature_names]
        pc_names = [f'PC{i+1}' for i in range(n_components)]
        
        # 创建DataFrame
        loadings_df = pd.DataFrame(
            loadings.T,
            index=cn_names,
            columns=pc_names
        )
        
        fig, axes = plt.subplots(1, 2, figsize=figsize)
        
        # 左图：热力图
        ax1 = axes[0]
        sns.heatmap(loadings_df, annot=True, fmt='.3f', cmap='RdBu_r', center=0,
                   ax=ax1, cbar_kws={'label': '载荷系数'}, 
                   linewidths=0.5, linecolor='white')
        ax1.set_title('【PCA热力图】因子-主成分载荷矩阵', fontsize=14, fontweight='bold')
        ax1.set_xlabel('主成分', fontsize=12)
        ax1.set_ylabel('因子', fontsize=12)
        
        # 添加解释：每个主成分代表什么
        var_ratio = pca_model.explained_variance_ratio_[:n_components]
        for i, (pc, var) in enumerate(zip(pc_names, var_ratio)):
            ax1.text(i + 0.5, -0.3, f'{var:.1%}', ha='center', va='top', 
                    fontsize=10, color='darkblue')
        
        # 右图：载荷绝对值条形图（显示各因子对各PC的贡献）
        ax2 = axes[1]
        abs_loadings = np.abs(loadings_df)
        abs_loadings.plot(kind='bar', ax=ax2, width=0.8, alpha=0.8)
        ax2.set_title('【因子贡献度】各因子对主成分的贡献', fontsize=14, fontweight='bold')
        ax2.set_xlabel('因子', fontsize=12)
        ax2.set_ylabel('载荷绝对值', fontsize=12)
        ax2.legend(title='主成分', loc='upper right')
        ax2.tick_params(axis='x', rotation=45)
        ax2.grid(True, alpha=0.3, axis='y')
        
        plt.tight_layout()
        plt.show()
        
        return loadings_df
    
    @staticmethod
    def plot_explained_variance(pca_model: PCA, figsize: Tuple = (14, 5)):
        """
        【解释方差分布图】展示各主成分的方差贡献
        
        包含：
        1. 各主成分方差贡献柱状图
        2. 累计方差贡献曲线
        3. 方差贡献饼图
        """
        n_components = pca_model.n_components_
        var_ratio = pca_model.explained_variance_ratio_
        cum_var_ratio = np.cumsum(var_ratio)
        
        fig, axes = plt.subplots(1, 3, figsize=figsize)
        
        # 图1：方差贡献柱状图 + 累计曲线
        ax1 = axes[0]
        x = range(1, n_components + 1)
        
        bars = ax1.bar(x, var_ratio * 100, color='steelblue', alpha=0.7, 
                       label='单个主成分', edgecolor='navy')
        ax1.plot(x, cum_var_ratio * 100, 'o-', color='#d62728', lw=2.5, 
                markersize=8, label='累计贡献')
        
        # 标注数值
        for i, (bar, v, cv) in enumerate(zip(bars, var_ratio, cum_var_ratio)):
            ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
                    f'{v*100:.1f}%', ha='center', va='bottom', fontsize=9)
        
        # 80%和95%参考线
        ax1.axhline(80, color='green', ls='--', alpha=0.7, label='80%阈值')
        ax1.axhline(95, color='orange', ls='--', alpha=0.7, label='95%阈值')
        
        ax1.set_xlabel('主成分', fontsize=12)
        ax1.set_ylabel('方差贡献率 (%)', fontsize=12)
        ax1.set_title('【方差贡献分布】主成分解释方差', fontsize=14, fontweight='bold')
        ax1.legend(loc='center right', fontsize=9)
        ax1.set_xticks(x)
        ax1.grid(True, alpha=0.3, axis='y')
        
        # 图2：帕累托图（排序后的方差贡献）
        ax2 = axes[1]
        sorted_idx = np.argsort(var_ratio)[::-1]
        sorted_var = var_ratio[sorted_idx]
        sorted_cum = np.cumsum(sorted_var)
        
        colors = plt.cm.Blues(np.linspace(0.8, 0.3, n_components))
        ax2.bar(range(n_components), sorted_var * 100, color=colors, 
                edgecolor='navy', alpha=0.8)
        ax2_twin = ax2.twinx()
        ax2_twin.plot(range(n_components), sorted_cum * 100, 'o-', 
                     color='#d62728', lw=2, markersize=6)
        ax2_twin.set_ylabel('累计贡献 (%)', color='#d62728', fontsize=11)
        
        ax2.set_xlabel('主成分排序', fontsize=12)
        ax2.set_ylabel('方差贡献率 (%)', fontsize=12)
        ax2.set_title('【帕累托图】方差贡献排序', fontsize=14, fontweight='bold')
        ax2.set_xticks(range(n_components))
        ax2.set_xticklabels([f'PC{i+1}' for i in sorted_idx])
        
        # 图3：饼图
        ax3 = axes[2]
        # 合并小于5%的成分
        threshold = 0.05
        main_components = var_ratio >= threshold
        main_var = var_ratio[main_components]
        other_var = var_ratio[~main_components].sum()
        
        if other_var > 0:
            pie_data = np.append(main_var, other_var)
            pie_labels = [f'PC{i+1}\n({v:.1%})' for i, v in enumerate(var_ratio) if v >= threshold]
            pie_labels.append(f'其他\n({other_var:.1%})')
        else:
            pie_data = main_var
            pie_labels = [f'PC{i+1}\n({v:.1%})' for i, v in enumerate(var_ratio) if v >= threshold]
        
        colors = plt.cm.Set3(np.linspace(0, 1, len(pie_data)))
        explode = [0.05 if i == 0 else 0 for i in range(len(pie_data))]
        
        wedges, texts, autotexts = ax3.pie(pie_data, labels=pie_labels, autopct='',
                                           colors=colors, explode=explode,
                                           shadow=True, startangle=90)
        ax3.set_title('【方差贡献饼图】', fontsize=14, fontweight='bold')
        
        plt.tight_layout()
        plt.show()
    
    @staticmethod
    def plot_pca_comprehensive(pca_model: PCA, X_pca: np.ndarray, labels: np.ndarray,
                               feature_names: List[str], style_names: List[str] = None,
                               figsize: Tuple = (18, 12)):
        """
        【PCA综合分析大图】一站式展示所有PCA分析结果
        """
        fig = plt.figure(figsize=figsize)
        gs = gridspec.GridSpec(2, 3, figure=fig, height_ratios=[1.2, 1])
        
        n_components = min(pca_model.n_components_, len(feature_names))
        loadings = pca_model.components_[:n_components, :len(feature_names)]
        var_ratio = pca_model.explained_variance_ratio_[:n_components]
        cn_names = [PCAVisualizer.CN_LABELS.get(f, f) for f in feature_names]
        
        # ===== 图1: PCA散点图 (Biplot) =====
        ax1 = fig.add_subplot(gs[0, 0])
        unique_labels = np.unique(labels)
        cmap = plt.get_cmap('tab10')
        
        for i, label in enumerate(unique_labels):
            mask = labels == label
            name = style_names[label] if style_names and label < len(style_names) else f'板块 {label}'
            ax1.scatter(X_pca[mask, 0], X_pca[mask, 1], c=[cmap(i)], alpha=0.6, s=30, label=name)
        
        # 绘制因子箭头
        scale = np.max(np.abs(X_pca[:, :2])) * 0.7
        for i, cn_name in enumerate(cn_names):
            if i < loadings.shape[1]:
                v = loadings[:2, i]
                ax1.arrow(0, 0, v[0]*scale, v[1]*scale, color='darkred', alpha=0.8,
                         width=0.015, head_width=0.08, head_length=0.04, zorder=10)
                ax1.text(v[0]*scale*1.15, v[1]*scale*1.15, cn_name, color='darkred',
                        fontweight='bold', fontsize=10, ha='center')
        
        ax1.set_xlabel(f'PC1 ({var_ratio[0]:.1%})', fontsize=11)
        ax1.set_ylabel(f'PC2 ({var_ratio[1]:.1%})', fontsize=11)
        ax1.set_title('PCA Biplot (散点+载荷)', fontsize=13, fontweight='bold')
        ax1.legend(loc='upper right', fontsize=8)
        ax1.axhline(0, color='gray', lw=0.5, ls='--')
        ax1.axvline(0, color='gray', lw=0.5, ls='--')
        ax1.grid(True, alpha=0.3)
        
        # ===== 图2: 载荷热力图 =====
        ax2 = fig.add_subplot(gs[0, 1])
        loadings_df = pd.DataFrame(loadings.T, index=cn_names,
                                   columns=[f'PC{i+1}' for i in range(n_components)])
        sns.heatmap(loadings_df, annot=True, fmt='.2f', cmap='RdBu_r', center=0,
                   ax=ax2, cbar_kws={'shrink': 0.8}, linewidths=0.5)
        ax2.set_title('因子载荷矩阵', fontsize=13, fontweight='bold')
        
        # ===== 图3: 方差贡献 =====
        ax3 = fig.add_subplot(gs[0, 2])
        x = range(1, n_components + 1)
        cum_var = np.cumsum(var_ratio)
        
        ax3.bar(x, var_ratio * 100, color='steelblue', alpha=0.7, label='单独')
        ax3.plot(x, cum_var * 100, 'o-', color='#d62728', lw=2, markersize=8, label='累计')
        ax3.axhline(80, color='green', ls='--', alpha=0.6)
        ax3.axhline(95, color='orange', ls='--', alpha=0.6)
        
        for i, (v, cv) in enumerate(zip(var_ratio, cum_var)):
            ax3.text(i+1, v*100+2, f'{v*100:.1f}%', ha='center', fontsize=9)
        
        ax3.set_xlabel('主成分', fontsize=11)
        ax3.set_ylabel('方差贡献率 (%)', fontsize=11)
        ax3.set_title('方差解释分布', fontsize=13, fontweight='bold')
        ax3.legend(loc='center right')
        ax3.set_xticks(x)
        ax3.grid(True, alpha=0.3, axis='y')
        
        # ===== 图4: PC1-PC3 散点图 =====
        if X_pca.shape[1] >= 3:
            ax4 = fig.add_subplot(gs[1, 0])
            for i, label in enumerate(unique_labels):
                mask = labels == label
                name = style_names[label] if style_names and label < len(style_names) else f'板块 {label}'
                ax4.scatter(X_pca[mask, 0], X_pca[mask, 2], c=[cmap(i)], alpha=0.6, s=30, label=name)
            ax4.set_xlabel(f'PC1 ({var_ratio[0]:.1%})', fontsize=11)
            ax4.set_ylabel(f'PC3 ({var_ratio[2]:.1%})', fontsize=11)
            ax4.set_title('PC1 vs PC3', fontsize=13, fontweight='bold')
            ax4.legend(loc='upper right', fontsize=8)
            ax4.grid(True, alpha=0.3)
        
        # ===== 图5: 因子贡献度条形图 =====
        ax5 = fig.add_subplot(gs[1, 1])
        abs_loadings = np.abs(loadings_df)
        abs_loadings.plot(kind='bar', ax=ax5, width=0.8, alpha=0.8)
        ax5.set_title('因子对各PC的贡献度', fontsize=13, fontweight='bold')
        ax5.set_xlabel('因子', fontsize=11)
        ax5.set_ylabel('|载荷|', fontsize=11)
        ax5.legend(title='主成分', fontsize=8)
        ax5.tick_params(axis='x', rotation=45)
        ax5.grid(True, alpha=0.3, axis='y')
        
        # ===== 图6: 各聚类在PC空间的分布箱线图 =====
        ax6 = fig.add_subplot(gs[1, 2])
        cluster_pc1 = pd.DataFrame({'PC1': X_pca[:, 0], 'Cluster': labels})
        cluster_pc1['Cluster'] = cluster_pc1['Cluster'].map(
            lambda x: style_names[x] if style_names and x < len(style_names) else f'板块{x}'
        )
        sns.boxplot(data=cluster_pc1, x='Cluster', y='PC1', ax=ax6, palette='Set2')
        ax6.set_title('各风格在PC1上的分布', fontsize=13, fontweight='bold')
        ax6.tick_params(axis='x', rotation=30)
        ax6.grid(True, alpha=0.3, axis='y')
        
        plt.suptitle('【PCA深度分析综合报告】', fontsize=16, fontweight='bold', y=1.02)
        plt.tight_layout()
        plt.show()

class TransformerVisualizer:
    """Transformer 深度可视化器"""
    
    @staticmethod
    def plot_attention_heatmap(attention_weights: np.ndarray, 
                               layer_names: List[str] = None,
                               figsize: Tuple = (16, 6)):
        """
        【注意力热力图】展示各层/各头的注意力分布
        
        Parameters:
        -----------
        attention_weights : np.ndarray
            形状可以是 [n_layers, n_heads, seq_len, seq_len] 或 [n_heads, seq_len, seq_len]
        """
        if isinstance(attention_weights, torch.Tensor):
            attention_weights = attention_weights.detach().cpu().numpy()
        
        # 处理不同维度的注意力权重
        if len(attention_weights.shape) == 4:
            # [batch, heads, seq, seq] -> 取第一个batch
            attn = attention_weights[0]
            n_heads = attn.shape[0]
        elif len(attention_weights.shape) == 3:
            # [heads, seq, seq]
            attn = attention_weights
            n_heads = attn.shape[0]
        else:
            # [seq, seq]
            attn = attention_weights.reshape(1, *attention_weights.shape)
            n_heads = 1
        
        # 创建子图
        n_cols = min(4, n_heads)
        n_rows = (n_heads + n_cols - 1) // n_cols
        
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(figsize[0], figsize[1] * n_rows / 2))
        if n_heads == 1:
            axes = np.array([[axes]])
        elif n_rows == 1:
            axes = axes.reshape(1, -1)
        
        for i in range(n_heads):
            row, col = i // n_cols, i % n_cols
            ax = axes[row, col]
            
            im = ax.imshow(attn[i], cmap='Blues', aspect='auto')
            ax.set_title(f'Head {i+1}', fontsize=11, fontweight='bold')
            ax.set_xlabel('Key位置', fontsize=9)
            ax.set_ylabel('Query位置', fontsize=9)
            plt.colorbar(im, ax=ax, shrink=0.8)
        
        # 隐藏多余的子图
        for i in range(n_heads, n_rows * n_cols):
            row, col = i // n_cols, i % n_cols
            axes[row, col].axis('off')
        
        plt.suptitle('【多头注意力热力图】各注意力头的关注模式', 
                    fontsize=14, fontweight='bold', y=1.02)
        plt.tight_layout()
        plt.show()
    
    @staticmethod
    def plot_attention_evolution(attention_weights_list: List[np.ndarray],
                                 layer_names: List[str] = None,
                                 figsize: Tuple = (14, 8)):
        """
        【注意力演化图】展示不同层的注意力变化
        
        Parameters:
        -----------
        attention_weights_list : List[np.ndarray]
            每层的注意力权重列表
        """
        n_layers = len(attention_weights_list)
        
        if layer_names is None:
            layer_names = [f'Layer {i+1}' for i in range(n_layers)]
        
        fig, axes = plt.subplots(2, n_layers, figsize=figsize)
        
        for i, (attn, name) in enumerate(zip(attention_weights_list, layer_names)):
            if isinstance(attn, torch.Tensor):
                attn = attn.detach().cpu().numpy()
            
            # 处理维度
            if len(attn.shape) == 4:
                attn = attn[0].mean(axis=0)  # 平均所有头
            elif len(attn.shape) == 3:
                attn = attn.mean(axis=0)
            
            # 上图：完整热力图
            ax1 = axes[0, i]
            im = ax1.imshow(attn, cmap='Reds', aspect='auto')
            ax1.set_title(name, fontsize=11, fontweight='bold')
            if i == 0:
                ax1.set_ylabel('Query', fontsize=10)
            plt.colorbar(im, ax=ax1, shrink=0.6)
            
            # 下图：最后一步的注意力分布
            ax2 = axes[1, i]
            last_step_attn = attn[-1, :]
            ax2.bar(range(len(last_step_attn)), last_step_attn, color='coral', alpha=0.7)
            ax2.set_xlabel('历史时间步', fontsize=10)
            if i == 0:
                ax2.set_ylabel('注意力权重', fontsize=10)
            ax2.grid(True, alpha=0.3)
        
        plt.suptitle('【注意力演化】各层Transformer的注意力模式变化', 
                    fontsize=14, fontweight='bold', y=1.02)
        plt.tight_layout()
        plt.show()
    
    @staticmethod
    def plot_hidden_states_distribution(hidden_states: np.ndarray,
                                        layer_name: str = "Hidden",
                                        figsize: Tuple = (14, 5)):
        """
        【隐藏状态分布】展示隐藏层激活值的分布
        
        Parameters:
        -----------
        hidden_states : np.ndarray
            形状 [batch, seq_len, d_model] 或 [seq_len, d_model]
        """
        if isinstance(hidden_states, torch.Tensor):
            hidden_states = hidden_states.detach().cpu().numpy()
        
        if len(hidden_states.shape) == 3:
            hidden_states = hidden_states[0]  # 取第一个batch
        
        seq_len, d_model = hidden_states.shape
        
        fig, axes = plt.subplots(1, 3, figsize=figsize)
        
        # 图1：激活值热力图
        ax1 = axes[0]
        im = ax1.imshow(hidden_states.T, cmap='RdBu_r', aspect='auto', 
                       vmin=-2, vmax=2)
        ax1.set_title('隐藏状态热力图', fontsize=12, fontweight='bold')
        ax1.set_xlabel('时间步', fontsize=10)
        ax1.set_ylabel('隐藏维度', fontsize=10)
        plt.colorbar(im, ax=ax1, shrink=0.8)
        
        # 图2：各时间步的激活分布
        ax2 = axes[1]
        for t in [0, seq_len//4, seq_len//2, 3*seq_len//4, seq_len-1]:
            if t < seq_len:
                ax2.hist(hidden_states[t], bins=30, alpha=0.5, label=f't={t}', density=True)
        ax2.set_title('各时间步激活分布', fontsize=12, fontweight='bold')
        ax2.set_xlabel('激活值', fontsize=10)
        ax2.set_ylabel('密度', fontsize=10)
        ax2.legend(fontsize=8)
        ax2.grid(True, alpha=0.3)
        
        # 图3：激活值统计
        ax3 = axes[2]
        mean_act = hidden_states.mean(axis=1)
        std_act = hidden_states.std(axis=1)
        
        ax3.fill_between(range(seq_len), mean_act - std_act, mean_act + std_act, 
                        alpha=0.3, color='steelblue')
        ax3.plot(range(seq_len), mean_act, 'b-', lw=2, label='均值')
        ax3.set_title('激活值均值±标准差', fontsize=12, fontweight='bold')
        ax3.set_xlabel('时间步', fontsize=10)
        ax3.set_ylabel('激活值', fontsize=10)
        ax3.legend()
        ax3.grid(True, alpha=0.3)
        
        plt.suptitle(f'【{layer_name}层隐藏状态分析】', fontsize=14, fontweight='bold', y=1.02)
        plt.tight_layout()
        plt.show()
    
    @staticmethod
    def plot_prediction_analysis(predictions: np.ndarray, targets: np.ndarray,
                                 cluster_names: List[str] = None,
                                 figsize: Tuple = (16, 10)):
        """
        【预测分析】展示模型预测与真实值的对比
        
        Parameters:
        -----------
        predictions : np.ndarray
            模型预测值 [n_samples, n_clusters]
        targets : np.ndarray
            真实目标值 [n_samples, n_clusters]
        """
        n_samples, n_clusters = predictions.shape
        
        if cluster_names is None:
            cluster_names = [f'板块{i}' for i in range(n_clusters)]
        
        fig = plt.figure(figsize=figsize)
        gs = gridspec.GridSpec(2, 3, figure=fig)
        
        # ===== 图1: 预测vs真实散点图 =====
        ax1 = fig.add_subplot(gs[0, 0])
        for i in range(n_clusters):
            ax1.scatter(targets[:, i], predictions[:, i], alpha=0.5, s=20, 
                       label=cluster_names[i])
        
        # 对角线
        min_val = min(targets.min(), predictions.min())
        max_val = max(targets.max(), predictions.max())
        ax1.plot([min_val, max_val], [min_val, max_val], 'r--', lw=2, label='完美预测')
        
        ax1.set_xlabel('真实收益率', fontsize=11)
        ax1.set_ylabel('预测收益率', fontsize=11)
        ax1.set_title('预测 vs 真实散点图', fontsize=13, fontweight='bold')
        ax1.legend(loc='upper left', fontsize=8)
        ax1.grid(True, alpha=0.3)
        
        # ===== 图2: 各板块预测误差分布 =====
        ax2 = fig.add_subplot(gs[0, 1])
        errors = predictions - targets
        error_df = pd.DataFrame(errors, columns=cluster_names)
        error_df.boxplot(ax=ax2)
        ax2.axhline(0, color='red', ls='--', lw=1.5)
        ax2.set_title('各板块预测误差分布', fontsize=13, fontweight='bold')
        ax2.set_xlabel('板块', fontsize=11)
        ax2.set_ylabel('预测误差', fontsize=11)
        ax2.tick_params(axis='x', rotation=30)
        ax2.grid(True, alpha=0.3, axis='y')
        
        # ===== 图3: 预测准确率（方向正确率）=====
        ax3 = fig.add_subplot(gs[0, 2])
        direction_correct = (np.sign(predictions) == np.sign(targets)).mean(axis=0)
        colors = ['green' if x > 0.5 else 'red' for x in direction_correct]
        bars = ax3.bar(range(n_clusters), direction_correct * 100, color=colors, alpha=0.7)
        ax3.axhline(50, color='gray', ls='--', lw=1.5, label='随机水平')
        ax3.set_xticks(range(n_clusters))
        ax3.set_xticklabels(cluster_names, rotation=30, ha='right')
        ax3.set_title('预测方向准确率', fontsize=13, fontweight='bold')
        ax3.set_ylabel('准确率 (%)', fontsize=11)
        ax3.legend()
        
        for bar, acc in zip(bars, direction_correct):
            ax3.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
                    f'{acc*100:.1f}%', ha='center', va='bottom', fontsize=9)
        ax3.grid(True, alpha=0.3, axis='y')
        
        # ===== 图4: 预测值时序图 =====
        ax4 = fig.add_subplot(gs[1, :2])
        for i in range(n_clusters):
            ax4.plot(predictions[:, i], alpha=0.7, lw=1.5, label=f'{cluster_names[i]}(预测)')
            ax4.plot(targets[:, i], '--', alpha=0.5, lw=1, label=f'{cluster_names[i]}(真实)')
        ax4.set_title('预测值与真实值时序对比', fontsize=13, fontweight='bold')
        ax4.set_xlabel('样本序号', fontsize=11)
        ax4.set_ylabel('收益率', fontsize=11)
        ax4.legend(loc='upper left', bbox_to_anchor=(1.02, 1), fontsize=8)
        ax4.grid(True, alpha=0.3)
        
        # ===== 图5: 残差自相关 =====
        ax5 = fig.add_subplot(gs[1, 2])
        avg_error = errors.mean(axis=1)
        lags = range(1, min(21, len(avg_error)))
        autocorr = [np.corrcoef(avg_error[:-lag], avg_error[lag:])[0, 1] for lag in lags]
        ax5.bar(lags, autocorr, color='steelblue', alpha=0.7)
        ax5.axhline(0, color='black', lw=0.5)
        ax5.axhline(1.96/np.sqrt(len(avg_error)), color='red', ls='--', alpha=0.7)
        ax5.axhline(-1.96/np.sqrt(len(avg_error)), color='red', ls='--', alpha=0.7)
        ax5.set_title('残差自相关检验', fontsize=13, fontweight='bold')
        ax5.set_xlabel('滞后阶数', fontsize=11)
        ax5.set_ylabel('自相关系数', fontsize=11)
        ax5.grid(True, alpha=0.3, axis='y')
        
        plt.suptitle('【模型预测深度分析】', fontsize=16, fontweight='bold', y=1.02)
        plt.tight_layout()
        plt.show()
        
        # 打印统计摘要
        print("\n【预测统计摘要】")
        print("-" * 50)
        mse = ((predictions - targets) ** 2).mean(axis=0)
        mae = np.abs(predictions - targets).mean(axis=0)
        corr = [np.corrcoef(predictions[:, i], targets[:, i])[0, 1] for i in range(n_clusters)]
        
        for i, name in enumerate(cluster_names):
            print(f"  {name}: MSE={mse[i]:.6f}, MAE={mae[i]:.6f}, "
                  f"Corr={corr[i]:.4f}, 方向准确率={direction_correct[i]:.2%}")
    
    @staticmethod
    def plot_temporal_attention_pattern(inputs: np.ndarray, attention: np.ndarray,
                                        predictions: np.ndarray,
                                        cluster_names: List[str] = None,
                                        figsize: Tuple = (16, 10)):
        if isinstance(attention, torch.Tensor):
            attention = attention.detach().cpu().numpy()
        
        seq_len, n_features = inputs.shape
        
        if cluster_names is None:
            cluster_names = [f'板块{i}' for i in range(n_features)]
        
        fig = plt.figure(figsize=figsize)
        gs = gridspec.GridSpec(3, 2, figure=fig, height_ratios=[1, 0.8, 1])
        
        # ===== 图1: 输入时序 =====
        ax1 = fig.add_subplot(gs[0, 0])
        cmap = plt.get_cmap('tab10')
        for i in range(n_features):
            ax1.plot(inputs[:, i], label=cluster_names[i], color=cmap(i), lw=1.5, alpha=0.8)
        ax1.set_title('输入：历史收益率序列', fontsize=13, fontweight='bold')
        ax1.set_xlabel('时间步', fontsize=11)
        ax1.set_ylabel('日收益率', fontsize=11)
        ax1.legend(loc='upper left', fontsize=8)
        ax1.grid(True, alpha=0.3)
        
        # ===== 图2: 输入累计收益 =====
        ax2 = fig.add_subplot(gs[0, 1])
        cum_returns = (1 + inputs).cumprod(axis=0) - 1
        for i in range(n_features):
            ax2.plot(cum_returns[:, i], label=cluster_names[i], color=cmap(i), lw=1.5, alpha=0.8)
        ax2.set_title('累计收益率', fontsize=13, fontweight='bold')
        ax2.set_xlabel('时间步', fontsize=11)
        ax2.set_ylabel('累计收益', fontsize=11)
        ax2.legend(loc='upper left', fontsize=8)
        ax2.grid(True, alpha=0.3)
        
        # ===== 图3: 注意力权重热力图 =====
        ax3 = fig.add_subplot(gs[1, :])
        
        # 处理注意力维度
        if len(attention.shape) == 4:
            attn_display = attention[0].mean(axis=0)  # [seq, seq]
        elif len(attention.shape) == 3:
            attn_display = attention.mean(axis=0)
        else:
            attn_display = attention
        
        im = ax3.imshow(attn_display, cmap='Reds', aspect='auto')
        ax3.set_title('注意力权重矩阵 (Query→Key)', fontsize=13, fontweight='bold')
        ax3.set_xlabel('Key位置 (历史时间步)', fontsize=11)
        ax3.set_ylabel('Query位置', fontsize=11)
        plt.colorbar(im, ax=ax3, shrink=0.6, label='注意力权重')
        
        # 标注最后一步的注意力焦点
        last_attn = attn_display[-1, :]
        top_k_idx = np.argsort(last_attn)[-3:]
        for idx in top_k_idx:
            ax3.axvline(idx, color='blue', ls='--', alpha=0.5, lw=1)
        
        # ===== 图4: 最后一步注意力分布 =====
        ax4 = fig.add_subplot(gs[2, 0])
        last_attn = attn_display[-1, :]
        colors = ['coral' if x > np.percentile(last_attn, 80) else 'steelblue' for x in last_attn]
        ax4.bar(range(len(last_attn)), last_attn, color=colors, alpha=0.7)
        ax4.set_title('预测时刻的注意力分布', fontsize=13, fontweight='bold')
        ax4.set_xlabel('历史时间步', fontsize=11)
        ax4.set_ylabel('注意力权重', fontsize=11)
        ax4.grid(True, alpha=0.3)
        
        # 标注关键时点
        top_idx = np.argmax(last_attn)
        ax4.annotate(f'最关注: t={top_idx}', xy=(top_idx, last_attn[top_idx]),
                    xytext=(top_idx + 5, last_attn[top_idx] + 0.02),
                    arrowprops=dict(arrowstyle='->', color='red'),
                    fontsize=10, color='red')
        
        # ===== 图5: 预测输出 =====
        ax5 = fig.add_subplot(gs[2, 1])
        best_idx = np.argmax(predictions)
        colors = ['#d62728' if i == best_idx else 'steelblue' for i in range(len(predictions))]
        bars = ax5.bar(range(len(predictions)), predictions, color=colors, alpha=0.7)
        ax5.set_title('预测输出：各板块预期收益', fontsize=13, fontweight='bold')
        ax5.set_xticks(range(len(predictions)))
        ax5.set_xticklabels(cluster_names, rotation=30, ha='right')
        ax5.set_ylabel('预测收益率', fontsize=11)
        ax5.grid(True, alpha=0.3, axis='y')
        
        for bar in bars:
            height = bar.get_height()
            ax5.text(bar.get_x() + bar.get_width()/2, height,
                    f'{height:.2%}', ha='center', va='bottom', fontsize=9)
        
        plt.suptitle('【Transformer推理过程全景图】', fontsize=16, fontweight='bold', y=1.02)
        plt.tight_layout()
        plt.show()
    
    @staticmethod
    def plot_gradient_flow(named_parameters, figsize: Tuple = (14, 6)):

        ave_grads = []
        max_grads = []
        layers = []
        
        for n, p in named_parameters:
            if p.requires_grad and p.grad is not None:
                layers.append(n)
                ave_grads.append(p.grad.abs().mean().item())
                max_grads.append(p.grad.abs().max().item())
        
        if not layers:
            print("没有可用的梯度信息")
            return
        
        fig, axes = plt.subplots(1, 2, figsize=figsize)
        
        # 图1：平均梯度
        ax1 = axes[0]
        ax1.barh(range(len(layers)), ave_grads, color='steelblue', alpha=0.7)
        ax1.set_yticks(range(len(layers)))
        ax1.set_yticklabels(layers, fontsize=8)
        ax1.set_xlabel('平均梯度', fontsize=11)
        ax1.set_title('各层平均梯度', fontsize=13, fontweight='bold')
        ax1.set_xscale('log')
        ax1.grid(True, alpha=0.3, axis='x')
        
        # 图2：最大梯度
        ax2 = axes[1]
        ax2.barh(range(len(layers)), max_grads, color='coral', alpha=0.7)
        ax2.set_yticks(range(len(layers)))
        ax2.set_yticklabels(layers, fontsize=8)
        ax2.set_xlabel('最大梯度', fontsize=11)
        ax2.set_title('各层最大梯度', fontsize=13, fontweight='bold')
        ax2.set_xscale('log')
        ax2.grid(True, alpha=0.3, axis='x')
        
        plt.suptitle('【梯度流分析】检查梯度消失/爆炸', fontsize=14, fontweight='bold', y=1.02)
        plt.tight_layout()
        plt.show()


