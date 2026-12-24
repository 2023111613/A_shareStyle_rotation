
import os
import numpy as np
import pandas as pd
import pickle
import random
import warnings
from datetime import datetime, timedelta
from typing import List, Dict, Optional
import time

warnings.filterwarnings('ignore')

# 配置参数
class FetcherConfig:
    """数据获取配置"""
    UQER_TOKEN = ""  #  在这里填入Token
    
    # 日期范围
    START_DATE = '20200101'  # 数据起始日期
    END_DATE = '20251230'    # 数据结束日期
    
    # 因子快照日期列表（用于滚动聚类）
    # 每隔20个交易日取一次因子快照
    FACTOR_SNAPSHOT_FREQ = 20  # 每N个交易日获取一次因子
    
    # 运行模式
    EXECUTION_MODE = 'FULL'  # 'FULL' 全市场 / 'SAMPLE' 采样模式
    SAMPLE_NUM = 300         # 采样模式下的股票数量
    
    # 数据保存路径
    DATA_DIR = './data'
    
    # 批处理大小（API限制）
    BATCH_SIZE = 300
    
    # API 调用间隔（秒）
    API_DELAY = 0.5

class UQERConnector:
    """UQER API 连接器"""
    
    def __init__(self, token: str):
        self.token = token
        self.client = None
        self.DataAPI = None
        self.connected = False
        
    def connect(self) -> bool:
        try:
            import uqer
            from uqer import DataAPI
            self.client = uqer.Client(token=self.token)
            self.DataAPI = DataAPI
            self.connected = True
            print("✓ UQER 连接成功")
            return True
        except ImportError:
            print("✗ 错误：未安装 uqer 包，请运行 pip install uqer")
            return False
        except Exception as e:
            print(f"✗ UQER 连接失败: {e}")
            return False
    
    def get_trading_days(self, start: str, end: str) -> List[str]:
        """获取交易日列表"""
        try:
            df = self.DataAPI.TradeCalGet(
                exchangeCD="XSHG",
                beginDate=start,
                endDate=end,
                field="calendarDate,isOpen",
                pandas="1"
            )
            trading_days = df[df['isOpen'] == 1]['calendarDate'].tolist()
            # 转换格式 2024-01-02 -> 20240102
            trading_days = [d.replace('-', '') for d in trading_days]
            return sorted(trading_days)
        except Exception as e:
            print(f"获取交易日失败: {e}")
            return []
class DataFetcher:
    # 因子字段映射
    FACTOR_FIELDS = ['ticker', 'LCAP', 'ETOP', 'ROE', 'NetProfitGrowRate', 'RSTR12', 'HSIGMA']
    FACTOR_RENAME = {
        'LCAP': 'Size', 
        'ETOP': 'Value', 
        'ROE': 'Quality',
        'NetProfitGrowRate': 'Growth', 
        'RSTR12': 'Momentum', 
        'HSIGMA': 'Volatility'
    }
    
    def __init__(self, connector: UQERConnector, config: FetcherConfig):
        self.connector = connector
        self.config = config
        self.DataAPI = connector.DataAPI
        
        # 确保数据目录存在
        os.makedirs(config.DATA_DIR, exist_ok=True)
        
    def fetch_stock_pool(self) -> pd.DataFrame:       
        try:
            df = self.DataAPI.EquGet(
                equTypeCD="A", 
                listStatusCD="L",
                field="ticker,secShortName,listDate,exchangeCD",
                pandas="1"
            )
            
            # 剔除ST
            df = df[~df['secShortName'].str.contains('ST', na=False)]
            # 剔除次新股（上市不满180天）
            cutoff_date = pd.to_datetime(self.config.END_DATE) - timedelta(days=180)
            df['listDate'] = pd.to_datetime(df['listDate'])
            df = df[df['listDate'] < cutoff_date]
            # 采样模式
            if self.config.EXECUTION_MODE == 'SAMPLE':
                random.seed(42)
                df = df.sample(n=min(self.config.SAMPLE_NUM, len(df)), random_state=42)
            return df
            
        except Exception as e:
            print(f"  ✗ 获取股票池失败: {e}")
            return pd.DataFrame()
    
    def fetch_industry_data(self, tickers: List[str]) -> pd.DataFrame:
        print("\n【2/5】获取行业分类...")
        
        all_data = []
        
        for i in range(0, len(tickers), self.config.BATCH_SIZE):
            batch = tickers[i:i + self.config.BATCH_SIZE]
            try:
                df = self.DataAPI.EquIndustryGet(
                    ticker=batch,
                    industryVersionCD="010303",  # 申万行业分类
                    field="ticker,industryName1,industryName2,intoDate",
                    pandas="1"
                )
                if df is not None and not df.empty:
                    # 取最新的行业分类
                    df = df.sort_values('intoDate').drop_duplicates(subset=['ticker'], keep='last')
                    all_data.append(df)
                    
                time.sleep(self.config.API_DELAY)
                
            except Exception as e:
                print(f"  警告：批次 {i//self.config.BATCH_SIZE + 1} 获取失败: {e}")
                continue
            
            if (i // self.config.BATCH_SIZE + 1) % 5 == 0:
                print(f"  进度: {min(i + self.config.BATCH_SIZE, len(tickers))}/{len(tickers)}")
        
        if all_data:
            result = pd.concat(all_data, ignore_index=True)
            print(f"  ✓ 获取 {len(result)} 条行业数据")
            return result
        return pd.DataFrame()
    
    def fetch_factors_snapshot(self, date: str, tickers: List[str]) -> Optional[pd.DataFrame]:
        all_data = []
        
        for i in range(0, len(tickers), self.config.BATCH_SIZE):
            batch = tickers[i:i + self.config.BATCH_SIZE]
            try:
                df = self.DataAPI.MktStockFactorsDateRangeGet(
                    ticker=batch,
                    beginDate=date,
                    endDate=date,
                    field=','.join(self.FACTOR_FIELDS),
                    pandas="1"
                )
                if df is not None and not df.empty:
                    all_data.append(df)
                    
                time.sleep(self.config.API_DELAY)
                
            except Exception as e:
                continue
        
        if all_data:
            result = pd.concat(all_data, ignore_index=True)
            # 重命名因子列
            result = result.rename(columns=self.FACTOR_RENAME)
            # 填充缺失值
            for col in self.FACTOR_RENAME.values():
                if col in result.columns:
                    result[col] = result[col].fillna(result[col].median())
            return result
        return None
    
    def fetch_multi_period_factors(self, tickers: List[str], 
                                   trading_days: List[str]) -> Dict[str, pd.DataFrame]:


        snapshot_dates = trading_days[::self.config.FACTOR_SNAPSHOT_FREQ]
        print(f"  共 {len(snapshot_dates)} 个因子快照日期")
        
        factors_dict = {}
        
        for idx, date in enumerate(snapshot_dates):
            df = self.fetch_factors_snapshot(date, tickers)
            if df is not None and not df.empty:
                factors_dict[date] = df
                
            if (idx + 1) % 5 == 0 or idx == len(snapshot_dates) - 1:
                print(f"  进度: {idx + 1}/{len(snapshot_dates)} ({date})")
        
        print(f"  ✓ 成功获取 {len(factors_dict)} 期因子数据")
        return factors_dict
    
    def fetch_price_data(self, tickers: List[str]) -> pd.DataFrame:
        all_data = []
        total_batches = (len(tickers) + self.config.BATCH_SIZE - 1) // self.config.BATCH_SIZE
        
        for i in range(0, len(tickers), self.config.BATCH_SIZE):
            batch = tickers[i:i + self.config.BATCH_SIZE]
            batch_num = i // self.config.BATCH_SIZE + 1
            
            try:
                df = self.DataAPI.MktEqudGet(
                    ticker=batch,
                    beginDate=self.config.START_DATE,
                    endDate=self.config.END_DATE,
                    field="tradeDate,ticker,preClosePrice,closePrice,chgPct,turnoverRate,negMarketValue",
                    pandas="1"
                )
                if df is not None and not df.empty:
                    all_data.append(df)
                    
                time.sleep(self.config.API_DELAY)
                
            except Exception as e:
                print(f"  警告：批次 {batch_num} 获取失败: {e}")
                continue
            
            if batch_num % 3 == 0 or batch_num == total_batches:
                print(f"  进度: {batch_num}/{total_batches}")
        
        if all_data:
            result = pd.concat(all_data, ignore_index=True)
            print(f"  ✓ 获取 {len(result)} 条行情记录")
            return result
        return pd.DataFrame()
    
    def process_and_save(self, stock_pool: pd.DataFrame, 
                         industry_data: pd.DataFrame,
                         factors_dict: Dict[str, pd.DataFrame],
                         price_data: pd.DataFrame,
                         trading_days: List[str]):
        # 1. 保存股票池
        stock_pool_path = os.path.join(self.config.DATA_DIR, 'stock_pool.csv')
        stock_pool.to_csv(stock_pool_path, index=False, encoding='utf-8-sig')
        print(f"  ✓ 股票池 -> {stock_pool_path}")
        
        # 2. 保存行业数据
        if not industry_data.empty:
            industry_path = os.path.join(self.config.DATA_DIR, 'industry.csv')
            industry_data.to_csv(industry_path, index=False, encoding='utf-8-sig')
            print(f"  ✓ 行业数据 -> {industry_path}")
        
        # 3. 保存因子数据（每期一个文件 + 汇总pickle）
        factors_dir = os.path.join(self.config.DATA_DIR, 'factors')
        os.makedirs(factors_dir, exist_ok=True)
        
        for date, df in factors_dict.items():
            factor_path = os.path.join(factors_dir, f'factors_{date}.csv')
            df.to_csv(factor_path, index=False, encoding='utf-8-sig')
        
        # 保存因子字典为pickle（便于快速加载）
        factors_pkl_path = os.path.join(self.config.DATA_DIR, 'factors_dict.pkl')
        with open(factors_pkl_path, 'wb') as f:
            pickle.dump(factors_dict, f)
        print(f"  ✓ 因子数据 -> {factors_dir}/ ({len(factors_dict)} 期)")
        
        # 4. 处理行情数据为收益率矩阵
        if not price_data.empty:
            # 原始行情
            price_path = os.path.join(self.config.DATA_DIR, 'price_raw.csv')
            price_data.to_csv(price_path, index=False, encoding='utf-8-sig')
            
            # 收益率透视表
            returns_pivot = price_data.pivot(
                index='tradeDate', 
                columns='ticker', 
                values='chgPct'
            ).fillna(0.0)
            
            returns_path = os.path.join(self.config.DATA_DIR, 'returns_matrix.csv')
            returns_pivot.to_csv(returns_path, encoding='utf-8-sig')
            
            # 保存为pickle（加载更快）
            returns_pkl_path = os.path.join(self.config.DATA_DIR, 'returns_matrix.pkl')
            returns_pivot.to_pickle(returns_pkl_path)
            
            print(f"  ✓ 收益率矩阵 -> {returns_path} ({returns_pivot.shape})")
            
            # 换手率透视表
            turnover_pivot = price_data.pivot(
                index='tradeDate',
                columns='ticker',
                values='turnoverRate'
            ).fillna(0.0)
            turnover_path = os.path.join(self.config.DATA_DIR, 'turnover_matrix.pkl')
            turnover_pivot.to_pickle(turnover_path)
            print(f"  ✓ 换手率矩阵 -> {turnover_path}")
        
        # 5. 保存交易日列表
        trading_days_path = os.path.join(self.config.DATA_DIR, 'trading_days.csv')
        pd.DataFrame({'trading_date': trading_days}).to_csv(trading_days_path, index=False)
        print(f"  ✓ 交易日列表 -> {trading_days_path}")
        
        # 6. 保存元数据
        metadata = {
            'start_date': self.config.START_DATE,
            'end_date': self.config.END_DATE,
            'n_stocks': len(stock_pool),
            'n_trading_days': len(trading_days),
            'n_factor_snapshots': len(factors_dict),
            'factor_snapshot_dates': list(factors_dict.keys()),
            'factor_columns': list(self.FACTOR_RENAME.values()),
            'fetch_time': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            'execution_mode': self.config.EXECUTION_MODE
        }
        
        metadata_path = os.path.join(self.config.DATA_DIR, 'metadata.pkl')
        with open(metadata_path, 'wb') as f:
            pickle.dump(metadata, f)
        print(f"  ✓ 元数据 -> {metadata_path}")
        
        print("\n" + "=" * 50)
        print("数据获取完成！文件保存在:", self.config.DATA_DIR)
        print("=" * 50)


def main():
    print("=" * 60)
    print("   UQER 数据获取器")
    print("   从优矿获取数据并保存到本地")
    print("=" * 60)
    
    config = FetcherConfig()
    
    # 检查 Token
    if config.UQER_TOKEN == "YOUR_TOKEN_HERE":
        return
    
    # 连接 UQER
    connector = UQERConnector(config.UQER_TOKEN)
    if not connector.connect():
        return
    
    # 获取交易日列表
    print("\n获取交易日列表...")
    trading_days = connector.get_trading_days(config.START_DATE, config.END_DATE)
    if not trading_days:
        print("无法获取交易日，程序终止")
        return
    print(f"  ✓ 共 {len(trading_days)} 个交易日")
    
    # 初始化数据获取器
    fetcher = DataFetcher(connector, config)
    
    # 1. 获取股票池
    stock_pool = fetcher.fetch_stock_pool()
    if stock_pool.empty:
        print("股票池为空，程序终止")
        return
    
    tickers = stock_pool['ticker'].tolist()
    
    # 2. 获取行业数据
    industry_data = fetcher.fetch_industry_data(tickers)
    
    # 3. 获取多期因子数据
    factors_dict = fetcher.fetch_multi_period_factors(tickers, trading_days)
    
    # 4. 获取行情数据
    price_data = fetcher.fetch_price_data(tickers)
    
    # 5. 处理并保存
    fetcher.process_and_save(
        stock_pool=stock_pool,
        industry_data=industry_data,
        factors_dict=factors_dict,
        price_data=price_data,
        trading_days=trading_days
    ) 
    # 打印数据摘要
    print("\n" + "=" * 60)
    print("数据摘要:")
    print(f"  • 股票数量: {len(stock_pool)}")
    print(f"  • 交易日数量: {len(trading_days)}")
    print(f"  • 因子快照数量: {len(factors_dict)}")
    print(f"  • 行情记录数量: {len(price_data)}")
    print(f"  • 数据目录: {os.path.abspath(config.DATA_DIR)}")
    print("=" * 60)


if __name__ == "__main__":
    main()
