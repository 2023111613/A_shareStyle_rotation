"""
================================================================================
政策数据爬取与NLP分析模块 - Policy Crawler & Sentiment Analyzer
================================================================================
功能：
1. 爬取官方政策公告（央行、国务院、证监会、银保监会/金融监管总局）
2. 政策文本NLP分析（情感倾向、利好/利空评分、关键词提取）
3. 政策因子构建（与现有量化框架整合）
4. 政策事件时间序列生成

数据来源：
- 中国人民银行：货币政策公告、利率决议
- 国务院：财政政策、宏观调控文件
- 证监会：资本市场监管政策
- 金融监管总局（原银保监会）：金融监管政策

使用方法：
1. 配置参数（日期范围、关键词等）
2. 运行爬虫获取政策数据
3. 执行NLP分析生成政策因子
4. 输出结果可直接导入 local_analyzer.py 使用
================================================================================
"""

import os
import re
import json
import time
import random
import pickle
import hashlib
import warnings
from datetime import datetime, timedelta
from typing import List, Dict, Optional, Tuple, Any
from dataclasses import dataclass, field
from collections import defaultdict

import numpy as np
import pandas as pd
import requests
from bs4 import BeautifulSoup
from urllib.parse import urljoin, quote

warnings.filterwarnings('ignore')


# ==========================================
# 配置参数
# ==========================================
@dataclass
class PolicyConfig:
    """政策爬取与分析配置"""
    
    # 日期范围（与 data_fetcher.py 保持一致）
    START_DATE: str = '20250101'
    END_DATE: str = '20251216'
    
    # 数据保存路径
    DATA_DIR: str = './data'
    POLICY_DIR: str = './data/policy'
    
    # 爬虫配置
    REQUEST_TIMEOUT: int = 30
    REQUEST_DELAY: Tuple[float, float] = (1.0, 3.0)  # 随机延迟范围
    MAX_RETRIES: int = 3
    MAX_PAGES_PER_SOURCE: int = 20  # 每个来源最多爬取页数
    
    # User-Agent 池
    USER_AGENTS: List[str] = field(default_factory=lambda: [
        'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36',
        'Mozilla/5.0 (Windows NT 10.0; Win64; x64; rv:121.0) Gecko/20100101 Firefox/121.0',
        'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/17.2 Safari/605.1.15',
    ])
    
    # NLP配置
    # 政策利好关键词（货币宽松、财政刺激、市场支持）
    POSITIVE_KEYWORDS: List[str] = field(default_factory=lambda: [
        # 货币政策宽松
        '降准', '降息', '下调', '宽松', '流动性充裕', '适度宽松', '灵活适度',
        '定向降准', '再贷款', '再贴现', 'MLF', 'LPR下调', '逆回购',
        # 财政刺激
        '减税', '降费', '专项债', '财政补贴', '扩大内需', '稳增长',
        '积极财政', '加大投入', '扩大支出', '转移支付',
        # 市场支持
        '利好', '支持', '鼓励', '促进', '推动', '加快', '深化改革',
        '扩大开放', '优化', '提升', '加强', '完善', '健全',
        '稳定市场', '提振信心', '激发活力', '释放潜力',
        # 行业利好
        '战略性新兴产业', '科技创新', '数字经济', '绿色发展',
        '高质量发展', '新质生产力', '产业升级',
    ])
    
    # 政策利空关键词（收紧、监管加强、风险警示）
    NEGATIVE_KEYWORDS: List[str] = field(default_factory=lambda: [
        # 货币政策收紧
        '加息', '上调', '收紧', '提高准备金', '回笼', '收缩',
        '稳健中性', '去杠杆', '控制信贷',
        # 监管加强
        '严禁', '禁止', '整顿', '清理', '规范', '查处', '处罚',
        '约谈', '问责', '监管', '风险', '违规', '违法',
        '打击', '取缔', '暂停', '限制', '收紧',
        # 风险警示
        '风险', '泡沫', '过热', '警惕', '防范', '化解',
        '系统性风险', '金融风险', '债务风险', '房地产风险',
        # 负面信号
        '下行压力', '不确定性', '挑战', '困难', '收缩', '下滑',
    ])
    
    # 行业分类关键词映射
    INDUSTRY_KEYWORDS: Dict[str, List[str]] = field(default_factory=lambda: {
        '银行': ['银行', '存款', '贷款', '利率', '信贷', '商业银行', '金融机构'],
        '证券': ['证券', '股票', '基金', '资本市场', '上市', 'IPO', '注册制', '退市'],
        '保险': ['保险', '保费', '理赔', '寿险', '财险', '养老保险'],
        '房地产': ['房地产', '住房', '楼市', '房价', '土地', '房贷', '限购', '限贷'],
        '科技': ['科技', '创新', '研发', '专利', '数字', '人工智能', '芯片', '半导体'],
        '新能源': ['新能源', '光伏', '风电', '储能', '电动车', '碳中和', '绿色'],
        '消费': ['消费', '内需', '零售', '电商', '促消费'],
        '医药': ['医药', '医疗', '药品', '医保', '集采', '创新药'],
        '制造业': ['制造', '工业', '产能', '智能制造', '高端装备'],
    })
    
    # 政策类型分类
    POLICY_TYPES: Dict[str, List[str]] = field(default_factory=lambda: {
        '货币政策': ['货币政策', '利率', '准备金', '公开市场', 'MLF', 'LPR', '再贷款'],
        '财政政策': ['财政', '税收', '专项债', '国债', '预算', '转移支付'],
        '监管政策': ['监管', '合规', '风控', '处罚', '整顿', '规范'],
        '产业政策': ['产业', '规划', '发展', '扶持', '补贴', '引导基金'],
        '改革政策': ['改革', '开放', '试点', '创新', '市场化'],
    })


# ==========================================
# 政策来源定义
# ==========================================
@dataclass
class PolicySource:
    """政策来源配置"""
    name: str                    # 来源名称
    short_name: str              # 简称
    base_url: str                # 基础URL
    list_url: str                # 列表页URL模板
    encoding: str = 'utf-8'      # 页面编码
    policy_type: str = ''        # 政策类型
    
    # 解析规则（CSS选择器）
    list_selector: str = ''      # 列表项选择器
    title_selector: str = ''     # 标题选择器
    date_selector: str = ''      # 日期选择器
    link_selector: str = ''      # 链接选择器
    content_selector: str = ''   # 正文选择器


# 预定义政策来源（2024年12月更新的URL结构）
POLICY_SOURCES = {
    'pboc': PolicySource(
        name='中国人民银行',
        short_name='央行',
        base_url='http://www.pbc.gov.cn',
        # 央行新闻发布/政策发布页面
        list_url='http://www.pbc.gov.cn/goutongjiaoliu/113456/113469/index.html',
        encoding='utf-8',
        policy_type='货币政策',
        list_selector='div.portlet ul li, div.portletContent ul li, table.bd_list tr',
        title_selector='a',
        date_selector='span.hui12',
        link_selector='a',
        content_selector='div#zoom, div.content, div.TRS_Editor',
    ),
    'pboc_lpr': PolicySource(
        name='中国人民银行LPR',
        short_name='央行LPR',
        base_url='http://www.pbc.gov.cn',
        # LPR公告专页
        list_url='https://www.pbc.gov.cn/zhengcehuobisi/125207/125213/125440/3876551/index.html',
        encoding='utf-8',
        policy_type='货币政策',
        list_selector='div.portlet ul li, table tr',
        title_selector='a',
        date_selector='span',
        link_selector='a',
        content_selector='div#zoom',
    ),
    'gov': PolicySource(
        name='国务院',
        short_name='国务院',
        base_url='https://www.gov.cn',
        list_url='https://www.gov.cn/zhengce/zuixin/index.htm',
        encoding='utf-8',
        policy_type='财政政策',
        list_selector='div.news_box ul li, ul.listTxt li',
        title_selector='a h4, a',
        date_selector='span.date, span',
        link_selector='a',
        content_selector='div.pages_content, div.article-content',
    ),
    'csrc': PolicySource(
        name='中国证监会',
        short_name='证监会',
        base_url='http://www.csrc.gov.cn',
        # 证监会新闻发布
        list_url='http://www.csrc.gov.cn/csrc/c100028/common_list.shtml',
        encoding='utf-8',
        policy_type='监管政策',
        list_selector='div.list-cont ul li, ul.list-box li',
        title_selector='a',
        date_selector='span',
        link_selector='a',
        content_selector='div.content, div.detail-content',
    ),
    'nfra': PolicySource(
        name='国家金融监督管理总局',
        short_name='金融监管总局',
        base_url='https://www.nfra.gov.cn',  # 新域名
        list_url='https://www.nfra.gov.cn/cn/view/pages/xinwenfabu/xinwenfabu.html',
        encoding='utf-8',
        policy_type='监管政策',
        list_selector='div.xwfb-list ul li, ul.n-list li',
        title_selector='a',
        date_selector='span',
        link_selector='a',
        content_selector='div.TRS_Editor, div.content',
    ),
}


# ==========================================
# 网络请求工具
# ==========================================
class RequestHelper:
    """HTTP请求助手类"""
    
    def __init__(self, config: PolicyConfig):
        self.config = config
        self.session = requests.Session()
        
    def _get_random_headers(self) -> Dict[str, str]:
        """生成随机请求头"""
        return {
            'User-Agent': random.choice(self.config.USER_AGENTS),
            'Accept': 'text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8',
            'Accept-Language': 'zh-CN,zh;q=0.9,en;q=0.8',
            'Accept-Encoding': 'gzip, deflate',
            'Connection': 'keep-alive',
            'Cache-Control': 'max-age=0',
        }
    
    def _random_delay(self):
        """随机延迟，避免被封"""
        delay = random.uniform(*self.config.REQUEST_DELAY)
        time.sleep(delay)
    
    def get(self, url: str, encoding: str = 'utf-8', retry: int = 0) -> Optional[str]:
        """
        发送GET请求获取页面内容
        
        Parameters:
        -----------
        url : str
            请求URL
        encoding : str
            页面编码
        retry : int
            当前重试次数
            
        Returns:
        --------
        Optional[str] : 页面HTML内容，失败返回None
        """
        try:
            self._random_delay()
            
            response = self.session.get(
                url,
                headers=self._get_random_headers(),
                timeout=self.config.REQUEST_TIMEOUT,
                verify=False  # 部分政府网站证书问题
            )
            response.encoding = encoding
            
            if response.status_code == 200:
                return response.text
            else:
                print(f"  ⚠ 请求失败 [{response.status_code}]: {url[:80]}...")
                
        except requests.exceptions.Timeout:
            print(f"  ⚠ 请求超时: {url[:80]}...")
        except requests.exceptions.ConnectionError:
            print(f"  ⚠ 连接错误: {url[:80]}...")
        except Exception as e:
            print(f"  ⚠ 请求异常: {e}")
        
        # 重试机制
        if retry < self.config.MAX_RETRIES:
            print(f"    重试 ({retry + 1}/{self.config.MAX_RETRIES})...")
            time.sleep(2 ** retry)  # 指数退避
            return self.get(url, encoding, retry + 1)
        
        return None


# ==========================================
# 政策爬虫
# ==========================================
class PolicyCrawler:
    """
    政策公告爬虫
    
    支持从多个官方来源爬取政策公告，并进行结构化存储
    """
    
    def __init__(self, config: PolicyConfig):
        self.config = config
        self.request_helper = RequestHelper(config)
        self.crawled_policies = []
        
        # 确保目录存在
        os.makedirs(config.POLICY_DIR, exist_ok=True)
        
    def _parse_date(self, date_str: str) -> Optional[str]:
        """
        解析日期字符串为标准格式 YYYYMMDD
        
        支持多种日期格式：
        - 2024-01-15
        - 2024年01月15日
        - 2024/01/15
        - 20240115
        """
        if not date_str:
            return None
            
        date_str = date_str.strip()
        
        # 尝试多种格式
        patterns = [
            (r'(\d{4})-(\d{1,2})-(\d{1,2})', '{0}{1:02d}{2:02d}'),
            (r'(\d{4})年(\d{1,2})月(\d{1,2})日', '{0}{1:02d}{2:02d}'),
            (r'(\d{4})/(\d{1,2})/(\d{1,2})', '{0}{1:02d}{2:02d}'),
            (r'(\d{4})(\d{2})(\d{2})', '{0}{1}{2}'),
        ]
        
        for pattern, fmt in patterns:
            match = re.search(pattern, date_str)
            if match:
                try:
                    y, m, d = int(match.group(1)), int(match.group(2)), int(match.group(3))
                    return fmt.format(y, m, d)
                except:
                    continue
        
        return None
    
    def _is_date_in_range(self, date_str: str) -> bool:
        """检查日期是否在配置的范围内"""
        if not date_str:
            return False
        return self.config.START_DATE <= date_str <= self.config.END_DATE
    
    def _generate_policy_id(self, source: str, title: str, date: str) -> str:
        """生成唯一的政策ID"""
        content = f"{source}_{title}_{date}"
        return hashlib.md5(content.encode()).hexdigest()[:12]
    
    def crawl_pboc(self) -> List[Dict]:
        """
        爬取中国人民银行政策公告
        
        主要来源：
        1. 新闻发布/政策发布
        2. LPR公告
        3. 货币政策执行报告
        """
        print("\n【央行】爬取中国人民银行政策公告...")
        
        policies = []
        
        # 来源1: 央行新闻发布
        urls = [
            'http://www.pbc.gov.cn/goutongjiaoliu/113456/113469/index.html',
            'http://www.pbc.gov.cn/zhengcehuobisi/125207/125213/125440/3876551/index.html',
        ]
        
        for url in urls:
            html = self.request_helper.get(url, 'utf-8')
            if not html:
                continue
            
            soup = BeautifulSoup(html, 'html.parser')
            
            # 尝试多个选择器
            selectors = [
                'div.portlet ul li',
                'div.portletContent ul li', 
                'table.bd_list tr',
                'div#list ul li',
                'ul.list_conts li',
            ]
            
            items = []
            for sel in selectors:
                items = soup.select(sel)
                if items:
                    break
            
            for item in items:
                try:
                    # 提取标题和链接
                    link_elem = item.select_one('a')
                    if not link_elem:
                        continue
                    
                    title = link_elem.get_text(strip=True)
                    if not title or len(title) < 5:
                        continue
                    
                    href = link_elem.get('href', '')
                    
                    # 提取日期 - 尝试多种格式
                    date_str = ''
                    date_selectors = ['span.hui12', 'span', 'td:last-child', 'em']
                    for ds in date_selectors:
                        date_elem = item.select_one(ds)
                        if date_elem:
                            text = date_elem.get_text(strip=True)
                            if re.search(r'\d{4}', text):
                                date_str = text
                                break
                    
                    # 如果没找到日期元素，尝试从文本中提取
                    if not date_str:
                        item_text = item.get_text()
                        date_match = re.search(r'(\d{4}[-/年]\d{1,2}[-/月]\d{1,2})', item_text)
                        if date_match:
                            date_str = date_match.group(1)
                    
                    date_normalized = self._parse_date(date_str)
                    
                    # 检查日期范围
                    if not self._is_date_in_range(date_normalized):
                        continue
                    
                    # 构造完整URL
                    if href and not href.startswith('http'):
                        href = urljoin('http://www.pbc.gov.cn', href)
                    
                    policy = {
                        'id': self._generate_policy_id('pboc', title, date_normalized),
                        'source': '央行',
                        'source_code': 'pboc',
                        'policy_type': '货币政策',
                        'title': title,
                        'url': href,
                        'date': date_normalized,
                        'content': '',
                    }
                    
                    # 去重检查
                    if not any(p['id'] == policy['id'] for p in policies):
                        policies.append(policy)
                    
                except Exception as e:
                    continue
        
        print(f"  ✓ 央行共获取 {len(policies)} 条政策")
        return policies
    
    def crawl_gov(self) -> List[Dict]:
        """
        爬取国务院政策公告
        
        主要来源：国务院政策文件库
        """
        print("\n【国务院】爬取国务院政策公告...")
        
        policies = []
        
        # 国务院政策API（JSON接口）
        api_url = "https://www.gov.cn/zhengce/zuixin/home.htm"
        
        html = self.request_helper.get(api_url)
        if html:
            soup = BeautifulSoup(html, 'html.parser')
            
            # 尝试多个选择器
            selectors = [
                'div.news_box ul li',
                'ul.list li',
                'div.listBox ul li',
            ]
            
            items = []
            for sel in selectors:
                items = soup.select(sel)
                if items:
                    break
            
            for item in items:
                try:
                    link_elem = item.select_one('a')
                    if not link_elem:
                        continue
                    
                    title = link_elem.get_text(strip=True)
                    href = link_elem.get('href', '')
                    
                    # 日期可能在不同位置
                    date_elem = item.select_one('span.date, span.time, em')
                    date_str = date_elem.get_text(strip=True) if date_elem else ''
                    date_normalized = self._parse_date(date_str)
                    
                    if not self._is_date_in_range(date_normalized):
                        continue
                    
                    if href and not href.startswith('http'):
                        href = urljoin('https://www.gov.cn', href)
                    
                    policy = {
                        'id': self._generate_policy_id('gov', title, date_normalized),
                        'source': '国务院',
                        'source_code': 'gov',
                        'policy_type': '财政政策',
                        'title': title,
                        'url': href,
                        'date': date_normalized,
                        'content': '',
                    }
                    
                    policies.append(policy)
                    
                except Exception as e:
                    continue
        
        print(f"  ✓ 国务院共获取 {len(policies)} 条政策")
        return policies
    
    def crawl_csrc(self) -> List[Dict]:
        """
        爬取证监会政策公告
        
        主要来源：证监会公告、新闻发布
        """
        print("\n【证监会】爬取中国证监会政策公告...")
        
        policies = []
        
        # 证监会公告列表页
        urls = [
            'http://www.csrc.gov.cn/csrc/c100028/common_list.shtml',
            'http://www.csrc.gov.cn/csrc/c100033/common_list.shtml',
        ]
        
        for url in urls:
            html = self.request_helper.get(url)
            if not html:
                continue
            
            soup = BeautifulSoup(html, 'html.parser')
            items = soup.select('div.list-box ul li, ul.lists li')
            
            for item in items:
                try:
                    link_elem = item.select_one('a')
                    if not link_elem:
                        continue
                    
                    title = link_elem.get_text(strip=True)
                    href = link_elem.get('href', '')
                    
                    date_elem = item.select_one('span')
                    date_str = date_elem.get_text(strip=True) if date_elem else ''
                    date_normalized = self._parse_date(date_str)
                    
                    if not self._is_date_in_range(date_normalized):
                        continue
                    
                    if href and not href.startswith('http'):
                        href = urljoin('http://www.csrc.gov.cn', href)
                    
                    policy = {
                        'id': self._generate_policy_id('csrc', title, date_normalized),
                        'source': '证监会',
                        'source_code': 'csrc',
                        'policy_type': '监管政策',
                        'title': title,
                        'url': href,
                        'date': date_normalized,
                        'content': '',
                    }
                    
                    policies.append(policy)
                    
                except Exception as e:
                    continue
        
        print(f"  ✓ 证监会共获取 {len(policies)} 条政策")
        return policies
    
    def crawl_eastmoney_news(self) -> List[Dict]:
        """
        爬取东方财富财经新闻（备用数据源）
        
        优点：
        1. API接口稳定
        2. 数据结构规范
        3. 包含政策相关新闻
        """
        print("\n【东方财富】爬取财经政策新闻（备用源）...")
        
        policies = []
        
        # 东方财富财经新闻API（政策/宏观分类）
        api_urls = [
            # 宏观经济新闻
            'https://np-listapi.eastmoney.com/comm/web/getNewsByColumns?client=web&biz=web_news_col&column=102&order=1&needContent=0&page_index=1&page_size=50',
            # 财经要闻
            'https://np-listapi.eastmoney.com/comm/web/getNewsByColumns?client=web&biz=web_news_col&column=350&order=1&needContent=0&page_index=1&page_size=50',
        ]
        
        for api_url in api_urls:
            try:
                self._random_delay()
                response = self.request_helper.session.get(
                    api_url,
                    headers=self.request_helper._get_random_headers(),
                    timeout=15
                )
                
                if response.status_code != 200:
                    continue
                
                data = response.json()
                
                if 'data' not in data or 'list' not in data['data']:
                    continue
                
                news_list = data['data']['list']
                
                for news in news_list:
                    try:
                        title = news.get('title', '')
                        
                        # 筛选政策相关新闻
                        policy_keywords = ['央行', '货币政策', '财政', '证监会', '监管', 
                                          '降准', '降息', 'LPR', '国务院', '政策', 
                                          '改革', '法规', '条例', '规定']
                        
                        if not any(kw in title for kw in policy_keywords):
                            continue
                        
                        # 解析日期
                        show_time = news.get('showTime', '')
                        date_normalized = self._parse_date(show_time)
                        
                        if not self._is_date_in_range(date_normalized):
                            continue
                        
                        # 确定来源
                        source = '财经媒体'
                        source_code = 'eastmoney'
                        policy_type = '综合'
                        
                        if '央行' in title or '货币' in title:
                            source = '央行相关'
                            policy_type = '货币政策'
                        elif '证监会' in title:
                            source = '证监会相关'
                            policy_type = '监管政策'
                        elif '财政' in title or '税' in title:
                            source = '财政相关'
                            policy_type = '财政政策'
                        
                        url = news.get('url', '')
                        
                        policy = {
                            'id': self._generate_policy_id('eastmoney', title, date_normalized),
                            'source': source,
                            'source_code': source_code,
                            'policy_type': policy_type,
                            'title': title,
                            'url': url,
                            'date': date_normalized,
                            'content': news.get('digest', ''),
                        }
                        
                        if not any(p['id'] == policy['id'] for p in policies):
                            policies.append(policy)
                            
                    except Exception as e:
                        continue
                        
            except Exception as e:
                print(f"  ⚠ 东方财富API请求失败: {e}")
                continue
        
        print(f"  ✓ 东方财富共获取 {len(policies)} 条政策相关新闻")
        return policies
    
    def _random_delay(self):
        """随机延迟"""
        delay = random.uniform(*self.config.REQUEST_DELAY)
        time.sleep(delay)

    def crawl_nfra(self) -> List[Dict]:
        """
        爬取金融监管总局（原银保监会）政策公告

        注：2023年机构改革后，银保监会并入新成立的国家金融监督管理总局(NFRA)
        """
        print("\n【金融监管总局】爬取金融监管政策公告...")

        policies = []

        # 新域名 nfra.gov.cn
        urls = [
            'https://www.nfra.gov.cn/cn/view/pages/xinwenfabu/xinwenfabu.html',
            'https://www.nfra.gov.cn/cn/view/pages/zhengcefagui/zhengcefagui.html',
            'https://www.csrc.gov.cn/csrc/c100029/common_list.shtml'
        ]

        for url in urls:
            html = self.request_helper.get(url)
            if not html:
                continue

            soup = BeautifulSoup(html, 'html.parser')

            selectors = [
                'div.xwfb-list ul li',
                'ul.n-list li',
                'div.list-box ul li',
                'table.list tr',
            ]

            items = []
            for sel in selectors:
                items = soup.select(sel)
                if items:
                    break

            for item in items:
                try:
                    link_elem = item.select_one('a')
                    if not link_elem:
                        continue

                    title = link_elem.get_text(strip=True)
                    if not title or len(title) < 5:
                        continue

                    href = link_elem.get('href', '')

                    # 提取日期
                    date_str = ''
                    for ds in ['span', 'td:last-child', 'em']:
                        date_elem = item.select_one(ds)
                        if date_elem:
                            text = date_elem.get_text(strip=True)
                            if re.search(r'\d{4}', text):
                                date_str = text
                                break

                    date_normalized = self._parse_date(date_str)

                    if not self._is_date_in_range(date_normalized):
                        continue

                    if href and not href.startswith('http'):
                        href = urljoin('https://www.nfra.gov.cn', href)

                    policy = {
                        'id': self._generate_policy_id('nfra', title, date_normalized),
                        'source': '金融监管总局',
                        'source_code': 'nfra',
                        'policy_type': '监管政策',
                        'title': title,
                        'url': href,
                        'date': date_normalized,
                        'content': '',
                    }

                    if not any(p['id'] == policy['id'] for p in policies):
                        policies.append(policy)

                except Exception as e:
                    continue

        print(f"  ✓ 金融监管总局共获取 {len(policies)} 条政策")
        return policies

    def crawl_cbirc(self) -> List[Dict]:
        """兼容旧名：调用 `crawl_nfra`（CBIRC -> NFRA 机构调整后保留兼容接口）"""
        print("⚠️ 兼容调用: crawl_cbirc -> crawl_nfra")
        return self.crawl_nfra()
    
    def fetch_policy_content(self, policy: Dict) -> str:
        """
        获取政策正文内容
        
        Parameters:
        -----------
        policy : Dict
            政策信息字典
            
        Returns:
        --------
        str : 政策正文
        """
        if not policy.get('url'):
            return ''
        
        html = self.request_helper.get(policy['url'])
        if not html:
            return ''
        
        soup = BeautifulSoup(html, 'html.parser')
        
        # 尝试多个正文选择器
        content_selectors = [
            'div#zoom',
            'div.TRS_Editor',
            'div.content',
            'div.pages_content',
            'div.article-content',
            'div.main-content',
            'article',
        ]
        
        for sel in content_selectors:
            content_elem = soup.select_one(sel)
            if content_elem:
                # 清理内容
                for tag in content_elem.select('script, style, iframe'):
                    tag.decompose()
                
                text = content_elem.get_text(separator='\n', strip=True)
                if len(text) > 100:  # 有效内容
                    return text
        
        return ''
    
    def crawl_all(self, fetch_content: bool = False) -> pd.DataFrame:
        """
        爬取所有来源的政策公告
        
        Parameters:
        -----------
        fetch_content : bool
            是否获取政策正文（较慢）
            
        Returns:
        --------
        pd.DataFrame : 政策数据表
        """
        print("=" * 60)
        print("  政策数据爬取")
        print("=" * 60)
        print(f"日期范围: {self.config.START_DATE} ~ {self.config.END_DATE}")
        
        all_policies = []
        
        # 爬取官方来源
        all_policies.extend(self.crawl_pboc())
        all_policies.extend(self.crawl_gov())
        all_policies.extend(self.crawl_csrc())
        all_policies.extend(self.crawl_cbirc())
        
        # 如果官方来源数据不足，使用备用数据源
        if len(all_policies) < 20:
            print("\n⚠ 官方来源数据较少，启用备用数据源...")
            all_policies.extend(self.crawl_eastmoney_news())
        
        # 去重
        seen_ids = set()
        unique_policies = []
        for p in all_policies:
            if p['id'] not in seen_ids:
                seen_ids.add(p['id'])
                unique_policies.append(p)
        
        print(f"\n去重后共 {len(unique_policies)} 条政策")
        
        # 如果仍然没有数据，使用模拟数据
        if len(unique_policies) < 5:
            print("\n⚠ 爬取数据不足，使用模拟数据进行演示...")
            simulator = PolicyDataSimulator(self.config)
            sim_df = simulator.generate_simulated_policies(80)
            unique_policies = sim_df.to_dict('records')
        
        # 获取正文（可选）
        if fetch_content and unique_policies:
            print("\n获取政策正文...")
            for i, policy in enumerate(unique_policies):
                if not policy.get('content'):
                    policy['content'] = self.fetch_policy_content(policy)
                if (i + 1) % 10 == 0:
                    print(f"  进度: {i + 1}/{len(unique_policies)}")
        
        self.crawled_policies = unique_policies
        
        # 转换为DataFrame
        df = pd.DataFrame(unique_policies)
        if not df.empty:
            df = df.sort_values('date', ascending=False).reset_index(drop=True)
        
        return df
    
    def save_policies(self, df: pd.DataFrame):
        """保存政策数据"""
        if df.empty:
            print("⚠ 无政策数据可保存")
            return
        
        # CSV格式
        csv_path = os.path.join(self.config.POLICY_DIR, 'policies.csv')
        df.to_csv(csv_path, index=False, encoding='utf-8-sig')
        print(f"  ✓ 政策数据 -> {csv_path}")
        
        # Pickle格式（保留完整数据）
        pkl_path = os.path.join(self.config.POLICY_DIR, 'policies.pkl')
        df.to_pickle(pkl_path)
        print(f"  ✓ 政策数据 -> {pkl_path}")


# ==========================================
# NLP分析器
# ==========================================
class PolicyNLPAnalyzer:
    """
    政策文本NLP分析器
    
    功能：
    1. 情感分析（利好/利空评分）
    2. 关键词提取
    3. 政策分类（行业、类型）
    4. 政策强度评估
    """
    
    def __init__(self, config: PolicyConfig):
        self.config = config
        
        # 预编译正则表达式
        self._compile_patterns()
    
    def _compile_patterns(self):
        """预编译关键词匹配模式"""
        # 正面关键词模式
        self.positive_pattern = re.compile(
            '|'.join(re.escape(kw) for kw in self.config.POSITIVE_KEYWORDS),
            re.IGNORECASE
        )
        
        # 负面关键词模式
        self.negative_pattern = re.compile(
            '|'.join(re.escape(kw) for kw in self.config.NEGATIVE_KEYWORDS),
            re.IGNORECASE
        )
        
        # 行业关键词模式
        self.industry_patterns = {}
        for industry, keywords in self.config.INDUSTRY_KEYWORDS.items():
            self.industry_patterns[industry] = re.compile(
                '|'.join(re.escape(kw) for kw in keywords),
                re.IGNORECASE
            )
        
        # 政策类型模式
        self.policy_type_patterns = {}
        for ptype, keywords in self.config.POLICY_TYPES.items():
            self.policy_type_patterns[ptype] = re.compile(
                '|'.join(re.escape(kw) for kw in keywords),
                re.IGNORECASE
            )
    
    def analyze_sentiment(self, text: str) -> Dict[str, Any]:
        """
        情感分析：计算政策文本的利好/利空评分
        
        Parameters:
        -----------
        text : str
            政策文本（标题+正文）
            
        Returns:
        --------
        Dict : 情感分析结果
            - positive_count: 正面关键词数量
            - negative_count: 负面关键词数量
            - sentiment_score: 情感评分 (-1 ~ +1)
            - sentiment_label: 情感标签 (利好/利空/中性)
            - positive_keywords: 匹配的正面关键词
            - negative_keywords: 匹配的负面关键词
        """
        if not text:
            return {
                'positive_count': 0,
                'negative_count': 0,
                'sentiment_score': 0.0,
                'sentiment_label': '中性',
                'positive_keywords': [],
                'negative_keywords': [],
            }
        
        # 匹配正面关键词
        positive_matches = self.positive_pattern.findall(text)
        positive_count = len(positive_matches)
        positive_keywords = list(set(positive_matches))
        
        # 匹配负面关键词
        negative_matches = self.negative_pattern.findall(text)
        negative_count = len(negative_matches)
        negative_keywords = list(set(negative_matches))
        
        # 计算情感评分
        total = positive_count + negative_count
        if total == 0:
            sentiment_score = 0.0
        else:
            # 使用tanh函数映射到 (-1, 1)
            raw_score = (positive_count - negative_count) / total
            sentiment_score = np.tanh(raw_score * 2)  # 放大差异
        
        # 情感标签
        if sentiment_score > 0.2:
            sentiment_label = '利好'
        elif sentiment_score < -0.2:
            sentiment_label = '利空'
        else:
            sentiment_label = '中性'
        
        return {
            'positive_count': positive_count,
            'negative_count': negative_count,
            'sentiment_score': round(sentiment_score, 4),
            'sentiment_label': sentiment_label,
            'positive_keywords': positive_keywords[:10],  # 最多保留10个
            'negative_keywords': negative_keywords[:10],
        }
    
    def classify_industry(self, text: str) -> Dict[str, Any]:
        """
        行业分类：识别政策相关的行业
        
        Returns:
        --------
        Dict : 行业分类结果
            - primary_industry: 主要相关行业
            - related_industries: 所有相关行业
            - industry_scores: 各行业相关度评分
        """
        if not text:
            return {
                'primary_industry': '综合',
                'related_industries': [],
                'industry_scores': {},
            }
        
        industry_scores = {}
        
        for industry, pattern in self.industry_patterns.items():
            matches = pattern.findall(text)
            if matches:
                # 根据匹配次数计算相关度
                industry_scores[industry] = len(matches)
        
        if not industry_scores:
            return {
                'primary_industry': '综合',
                'related_industries': [],
                'industry_scores': {},
            }
        
        # 排序
        sorted_industries = sorted(industry_scores.items(), key=lambda x: x[1], reverse=True)
        
        return {
            'primary_industry': sorted_industries[0][0],
            'related_industries': [ind for ind, _ in sorted_industries],
            'industry_scores': dict(sorted_industries),
        }
    
    def classify_policy_type(self, text: str) -> str:
        """
        政策类型分类
        
        Returns:
        --------
        str : 政策类型
        """
        if not text:
            return '其他'
        
        type_scores = {}
        
        for ptype, pattern in self.policy_type_patterns.items():
            matches = pattern.findall(text)
            if matches:
                type_scores[ptype] = len(matches)
        
        if not type_scores:
            return '其他'
        
        return max(type_scores.items(), key=lambda x: x[1])[0]
    
    def calculate_policy_intensity(self, text: str) -> float:
        """
        计算政策强度/力度
        
        基于以下因素：
        1. 文本长度
        2. 关键词密度
        3. 强调词汇
        
        Returns:
        --------
        float : 政策强度评分 (0 ~ 1)
        """
        if not text:
            return 0.0
        
        # 强调词汇
        intensity_words = [
            '重大', '重要', '紧急', '立即', '全面', '深入', '大力',
            '严格', '坚决', '强化', '加大', '提高', '必须', '务必',
            '战略', '核心', '关键', '突破', '改革', '创新',
        ]
        
        intensity_pattern = re.compile('|'.join(intensity_words))
        intensity_matches = intensity_pattern.findall(text)
        
        # 计算强度分数
        text_len = len(text)
        keyword_density = len(intensity_matches) / max(text_len / 100, 1)
        
        # 归一化到 0-1
        intensity = min(keyword_density / 2, 1.0)
        
        return round(intensity, 4)
    
    def analyze_policy(self, policy: Dict) -> Dict[str, Any]:
        """
        综合分析单条政策
        
        Parameters:
        -----------
        policy : Dict
            政策信息字典
            
        Returns:
        --------
        Dict : 分析结果
        """
        # 合并标题和正文
        text = policy.get('title', '') + ' ' + policy.get('content', '')
        
        # 情感分析
        sentiment = self.analyze_sentiment(text)
        
        # 行业分类
        industry = self.classify_industry(text)
        
        # 政策类型
        policy_type = self.classify_policy_type(text)
        
        # 政策强度
        intensity = self.calculate_policy_intensity(text)
        
        return {
            **policy,
            **sentiment,
            **industry,
            'policy_type_nlp': policy_type,
            'intensity': intensity,
        }
    
    def analyze_batch(self, policies: List[Dict]) -> pd.DataFrame:
        """
        批量分析政策
        
        Parameters:
        -----------
        policies : List[Dict]
            政策列表
            
        Returns:
        --------
        pd.DataFrame : 分析结果
        """
        print("\n【NLP分析】政策文本分析...")
        
        results = []
        for i, policy in enumerate(policies):
            result = self.analyze_policy(policy)
            results.append(result)
            
            if (i + 1) % 50 == 0:
                print(f"  进度: {i + 1}/{len(policies)}")
        
        df = pd.DataFrame(results)
        print(f"  ✓ 完成 {len(results)} 条政策分析")
        
        return df


# ==========================================
# 政策因子构建器
# ==========================================
class PolicyFactorBuilder:
    """
    政策因子构建器
    
    将NLP分析结果转换为可与量化模型整合的因子
    """
    
    def __init__(self, config: PolicyConfig):
        self.config = config
    
    def build_daily_sentiment_factor(self, df: pd.DataFrame, 
                                     trading_days: List[str]) -> pd.DataFrame:
        """
        构建每日政策情感因子
        
        Parameters:
        -----------
        df : pd.DataFrame
            政策NLP分析结果
        trading_days : List[str]
            交易日列表
            
        Returns:
        --------
        pd.DataFrame : 每日政策因子
            - date: 日期
            - policy_sentiment: 当日政策情感均值
            - policy_count: 当日政策数量
            - policy_intensity: 当日政策强度均值
            - sentiment_ma5: 5日情感移动平均
            - sentiment_ma20: 20日情感移动平均
        """
        print("\n【因子构建】生成每日政策情感因子...")
        
        if df.empty:
            print("  ⚠ 无政策数据")
            return pd.DataFrame()
        
        # 按日期聚合
        daily_stats = df.groupby('date').agg({
            'sentiment_score': ['mean', 'std', 'count'],
            'intensity': 'mean',
            'positive_count': 'sum',
            'negative_count': 'sum',
        }).reset_index()
        
        # 扁平化列名
        daily_stats.columns = [
            'date', 
            'sentiment_mean', 'sentiment_std', 'policy_count',
            'intensity_mean',
            'positive_total', 'negative_total'
        ]
        
        # 填充缺失日期
        all_dates = pd.DataFrame({'date': trading_days})
        daily_factors = all_dates.merge(daily_stats, on='date', how='left')
        
        # 填充缺失值（无政策日用0）
        daily_factors['sentiment_mean'] = daily_factors['sentiment_mean'].fillna(0)
        daily_factors['sentiment_std'] = daily_factors['sentiment_std'].fillna(0)
        daily_factors['policy_count'] = daily_factors['policy_count'].fillna(0)
        daily_factors['intensity_mean'] = daily_factors['intensity_mean'].fillna(0)
        daily_factors['positive_total'] = daily_factors['positive_total'].fillna(0)
        daily_factors['negative_total'] = daily_factors['negative_total'].fillna(0)
        
        # 计算移动平均
        daily_factors['sentiment_ma5'] = daily_factors['sentiment_mean'].rolling(5, min_periods=1).mean()
        daily_factors['sentiment_ma20'] = daily_factors['sentiment_mean'].rolling(20, min_periods=1).mean()
        
        # 计算累计情感（衰减）
        decay = 0.9
        cumulative = []
        prev = 0
        for val in daily_factors['sentiment_mean']:
            curr = prev * decay + val
            cumulative.append(curr)
            prev = curr
        daily_factors['sentiment_cumulative'] = cumulative
        
        # 情感动量（变化率）
        daily_factors['sentiment_momentum'] = daily_factors['sentiment_ma5'] - daily_factors['sentiment_ma20']
        
        print(f"  ✓ 生成 {len(daily_factors)} 天的政策因子")
        
        return daily_factors
    
    def build_industry_sentiment_factor(self, df: pd.DataFrame,
                                        trading_days: List[str]) -> pd.DataFrame:
        """
        构建行业维度的政策情感因子
        
        Returns:
        --------
        pd.DataFrame : 行业-日期 政策因子矩阵
        """
        print("\n【因子构建】生成行业政策情感因子...")
        
        if df.empty or 'primary_industry' not in df.columns:
            return pd.DataFrame()
        
        # 按日期和行业聚合
        industry_daily = df.groupby(['date', 'primary_industry']).agg({
            'sentiment_score': 'mean',
            'intensity': 'mean',
        }).reset_index()
        
        # 透视为矩阵
        sentiment_matrix = industry_daily.pivot(
            index='date',
            columns='primary_industry',
            values='sentiment_score'
        ).fillna(0)
        
        # 对齐到交易日
        sentiment_matrix = sentiment_matrix.reindex(trading_days).fillna(0)
        
        print(f"  ✓ 生成 {sentiment_matrix.shape} 的行业情感矩阵")
        
        return sentiment_matrix
    
    def build_policy_event_series(self, df: pd.DataFrame,
                                  threshold: float = 0.5) -> pd.DataFrame:
        """
        构建政策事件序列（重大政策标记）
        
        Parameters:
        -----------
        df : pd.DataFrame
            政策NLP分析结果
        threshold : float
            情感阈值，超过此值标记为重大事件
            
        Returns:
        --------
        pd.DataFrame : 政策事件序列
        """
        print("\n【因子构建】生成政策事件序列...")
        
        if df.empty:
            return pd.DataFrame()
        
        # 筛选重大政策
        major_positive = df[df['sentiment_score'] >= threshold].copy()
        major_negative = df[df['sentiment_score'] <= -threshold].copy()
        
        major_positive['event_type'] = '重大利好'
        major_negative['event_type'] = '重大利空'
        
        events = pd.concat([major_positive, major_negative])
        events = events.sort_values('date').reset_index(drop=True)
        
        print(f"  ✓ 识别 {len(events)} 个重大政策事件")
        print(f"    - 重大利好: {len(major_positive)} 个")
        print(f"    - 重大利空: {len(major_negative)} 个")
        
        return events[['date', 'title', 'source', 'sentiment_score', 'event_type']]
    
    def save_factors(self, daily_factors: pd.DataFrame,
                     industry_factors: pd.DataFrame,
                     events: pd.DataFrame):
        """保存政策因子"""
        
        policy_dir = self.config.POLICY_DIR
        os.makedirs(policy_dir, exist_ok=True)
        
        # 每日因子
        if not daily_factors.empty:
            path = os.path.join(policy_dir, 'policy_daily_factors.csv')
            daily_factors.to_csv(path, index=False, encoding='utf-8-sig')
            print(f"  ✓ 每日政策因子 -> {path}")
            
            # Pickle
            pkl_path = os.path.join(policy_dir, 'policy_daily_factors.pkl')
            daily_factors.to_pickle(pkl_path)
        
        # 行业因子
        if not industry_factors.empty:
            path = os.path.join(policy_dir, 'policy_industry_factors.csv')
            industry_factors.to_csv(path, encoding='utf-8-sig')
            print(f"  ✓ 行业政策因子 -> {path}")
            
            pkl_path = os.path.join(policy_dir, 'policy_industry_factors.pkl')
            industry_factors.to_pickle(pkl_path)
        
        # 事件序列
        if not events.empty:
            path = os.path.join(policy_dir, 'policy_events.csv')
            events.to_csv(path, index=False, encoding='utf-8-sig')
            print(f"  ✓ 政策事件序列 -> {path}")


# ==========================================
# 模拟数据生成器（备用）
# ==========================================
class PolicyDataSimulator:
    """
    政策数据模拟器
    
    当无法爬取真实数据时，生成模拟政策数据用于测试
    """
    
    def __init__(self, config: PolicyConfig):
        self.config = config
    
    def generate_simulated_policies(self, n_policies: int = 100) -> pd.DataFrame:
        """
        生成模拟政策数据
        
        Parameters:
        -----------
        n_policies : int
            生成政策数量
            
        Returns:
        --------
        pd.DataFrame : 模拟政策数据
        """
        print("\n【模拟数据】生成模拟政策数据...")
        
        np.random.seed(42)
        
        # 日期范围
        start = datetime.strptime(self.config.START_DATE, '%Y%m%d')
        end = datetime.strptime(self.config.END_DATE, '%Y%m%d')
        date_range = pd.date_range(start, end, freq='D')
        
        # 随机选择日期
        selected_dates = np.random.choice(date_range, n_policies, replace=True)
        
        # 来源和类型
        sources = ['央行', '国务院', '证监会', '金融监管总局']
        policy_types = ['货币政策', '财政政策', '监管政策', '产业政策']
        
        # 标题模板
        title_templates = {
            '央行': [
                '中国人民银行关于{action}的通知',
                '央行公开市场{action}公告',
                '货币政策委员会{quarter}季度例会',
            ],
            '国务院': [
                '国务院关于{action}的意见',
                '国务院办公厅关于{action}的通知',
                '{industry}发展规划（{year}）',
            ],
            '证监会': [
                '证监会发布{action}相关规定',
                '关于进一步{action}的通知',
                '{industry}上市公司监管指引',
            ],
            '金融监管总局': [
                '关于{industry}业务{action}的通知',
                '金融监管总局{action}指导意见',
                '{industry}风险管理指引',
            ],
        }
        
        actions = ['降准', '调整利率', '完善制度', '加强监管', '支持发展', '规范市场', '深化改革']
        industries = ['银行', '证券', '保险', '房地产', '科技', '新能源', '消费']
        
        policies = []
        for i, date in enumerate(selected_dates):
            # Ensure date is a pandas Timestamp for attribute access
            dt = pd.to_datetime(date)
            source = np.random.choice(sources)
            templates = title_templates[source]
            template = np.random.choice(templates)

            title = template.format(
                action=np.random.choice(actions),
                industry=np.random.choice(industries),
                quarter=np.random.choice(['一', '二', '三', '四']),
                year=dt.year,
            )

            # 模拟情感分数
            sentiment = np.random.normal(0, 0.4)
            sentiment = np.clip(sentiment, -1, 1)

            policy = {
                'id': f'sim_{i:04d}',
                'source': source,
                'source_code': source,
                'policy_type': np.random.choice(policy_types),
                'title': title,
                'url': '',
                'date': dt.strftime('%Y%m%d'),
                'content': '',
                'sentiment_score': round(sentiment, 4),
                'sentiment_label': '利好' if sentiment > 0.2 else ('利空' if sentiment < -0.2 else '中性'),
                'intensity': round(np.random.uniform(0.2, 0.8), 4),
                'primary_industry': np.random.choice(industries),
            }
            
            policies.append(policy)
        
        df = pd.DataFrame(policies)
        df = df.sort_values('date').reset_index(drop=True)
        
        print(f"  ✓ 生成 {len(df)} 条模拟政策")
        
        return df


# ==========================================
# 主流程
# ==========================================
def main():
    """主程序"""
    print("=" * 70)
    print("   政策数据爬取与NLP分析模块")
    print("   Policy Crawler & Sentiment Analyzer")
    print("=" * 70)
    
    config = PolicyConfig()
    
    # 创建目录
    os.makedirs(config.POLICY_DIR, exist_ok=True)
    
    # ========== Step 1: 爬取政策数据 ==========
    print("\n【Step 1】爬取政策公告...")
    
    crawler = PolicyCrawler(config)
    
    try:
        # 尝试爬取真实数据
        policy_df = crawler.crawl_all(fetch_content=False)
        
        if policy_df.empty:
            print("\n⚠ 未能爬取到真实数据，使用模拟数据...")
            simulator = PolicyDataSimulator(config)
            policy_df = simulator.generate_simulated_policies(100)
        
    except Exception as e:
        print(f"\n⚠ 爬取失败: {e}")
        print("使用模拟数据...")
        simulator = PolicyDataSimulator(config)
        policy_df = simulator.generate_simulated_policies(100)
    
    # 保存原始数据
    crawler.save_policies(policy_df)
    
    # ========== Step 2: NLP分析 ==========
    print("\n【Step 2】执行NLP情感分析...")
    
    nlp_analyzer = PolicyNLPAnalyzer(config)
    
    # 如果是爬取的数据，需要进行NLP分析
    if 'sentiment_score' not in policy_df.columns:
        policies_list = policy_df.to_dict('records')
        analyzed_df = nlp_analyzer.analyze_batch(policies_list)
    else:
        analyzed_df = policy_df
    
    # 保存分析结果
    analyzed_path = os.path.join(config.POLICY_DIR, 'policies_analyzed.csv')
    analyzed_df.to_csv(analyzed_path, index=False, encoding='utf-8-sig')
    print(f"  ✓ NLP分析结果 -> {analyzed_path}")
    
    # ========== Step 3: 构建政策因子 ==========
    print("\n【Step 3】构建政策因子...")
    
    # 加载交易日
    trading_days_path = os.path.join(config.DATA_DIR, 'trading_days.csv')
    if os.path.exists(trading_days_path):
        trading_days = pd.read_csv(trading_days_path)['trading_date'].tolist()
    else:
        # 使用日期范围
        start = datetime.strptime(config.START_DATE, '%Y%m%d')
        end = datetime.strptime(config.END_DATE, '%Y%m%d')
        trading_days = [d.strftime('%Y%m%d') for d in pd.date_range(start, end, freq='B')]
    
    factor_builder = PolicyFactorBuilder(config)
    
    # 每日情感因子
    daily_factors = factor_builder.build_daily_sentiment_factor(analyzed_df, trading_days)
    
    # 行业情感因子
    industry_factors = factor_builder.build_industry_sentiment_factor(analyzed_df, trading_days)
    
    # 政策事件序列
    events = factor_builder.build_policy_event_series(analyzed_df, threshold=0.4)
    
    # 保存因子
    factor_builder.save_factors(daily_factors, industry_factors, events)
    
    # ========== 输出摘要 ==========
    print("\n" + "=" * 70)
    print("【数据摘要】")
    print(f"  • 政策总数: {len(analyzed_df)}")
    print(f"  • 日期范围: {config.START_DATE} ~ {config.END_DATE}")
    
    if not analyzed_df.empty:
        sentiment_dist = analyzed_df['sentiment_label'].value_counts()
        print(f"  • 情感分布:")
        for label, count in sentiment_dist.items():
            print(f"    - {label}: {count} ({count/len(analyzed_df)*100:.1f}%)")
        
        source_dist = analyzed_df['source'].value_counts()
        print(f"  • 来源分布:")
        for source, count in source_dist.items():
            print(f"    - {source}: {count}")
    
    print(f"\n  • 数据保存目录: {os.path.abspath(config.POLICY_DIR)}")
    print("=" * 70)
    
    return analyzed_df, daily_factors


if __name__ == "__main__":
    main()