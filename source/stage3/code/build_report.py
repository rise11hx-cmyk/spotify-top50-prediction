"""Build the integrated Chinese analysis report and course-requirement mapping."""
from pathlib import Path
from xml.sax.saxutils import escape
import re
import json
import pandas as pd
from reportlab.pdfgen import canvas
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib import colors
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.units import mm
from reportlab.platypus import SimpleDocTemplate,Paragraph,Spacer,Table,TableStyle,Image,KeepTogether,PageBreak
from PIL import Image as PILImage

ROOT=Path(__file__).resolve().parents[1]
REPORT=ROOT/'report'
FONT=ROOT/'assets/fonts/ProjectCJK-Regular.ttf'
pdfmetrics.registerFont(TTFont('ProjectCJK',str(FONT)))
pdfmetrics.registerFontFamily('ProjectCJK',normal='ProjectCJK',bold='ProjectCJK',italic='ProjectCJK',boldItalic='ProjectCJK')
WIDTH=174*mm
BODY=ParagraphStyle('body',fontName='ProjectCJK',fontSize=10,leading=16,wordWrap='CJK',spaceAfter=5,textColor=colors.HexColor('#243746'),allowWidows=0,allowOrphans=0)
H1=ParagraphStyle('h1',parent=BODY,fontSize=15,leading=22,textColor=colors.HexColor('#126C63'),spaceBefore=16,spaceAfter=9,keepWithNext=True)
NOTE=ParagraphStyle('note',parent=BODY,fontSize=8.5,leading=12,textColor=colors.HexColor('#546A76'),spaceAfter=9)
SOURCE_NOTE=ParagraphStyle('source_note',parent=NOTE,keepWithNext=True)
TITLE=ParagraphStyle('title',parent=BODY,fontSize=24,leading=34,textColor=colors.HexColor('#153A4C'),spaceAfter=12)
CELL=ParagraphStyle('cell',parent=BODY,fontSize=8.5,leading=12,spaceAfter=0)
CAPTION=ParagraphStyle('caption',parent=NOTE,fontSize=9,leading=14)

def para(text,style=BODY):
    return Paragraph(escape(str(text)).replace('\n','<br/>'),style)

def table(rows,widths=None):
    n=max(len(row) for row in rows)
    rows=[row+['']*(n-len(row)) for row in rows]
    if widths is None:
        if n==3: proportions=[.38,.31,.31]
        elif n==4: proportions=[.40,.20,.20,.20]
        elif n==5:proportions=[.30,.18,.18,.18,.16]
        elif n==6:proportions=[.35,.13,.13,.13,.13,.13]
        else:proportions=[1/n]*n
        widths=[WIDTH*p for p in proportions]
    t=Table([[para(v,CELL) for v in row] for row in rows],colWidths=widths,repeatRows=1,hAlign='LEFT')
    t.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),colors.HexColor('#E8F0F3')),('VALIGN',(0,0),(-1,-1),'TOP'),
      ('LINEBELOW',(0,0),(-1,0),.6,colors.HexColor('#B7C9D0')),('LINEBELOW',(0,1),(-1,-1),.25,colors.HexColor('#DFE7EB')),
      ('LEFTPADDING',(0,0),(-1,-1),6),('RIGHTPADDING',(0,0),(-1,-1),6),('TOPPADDING',(0,0),(-1,-1),6),('BOTTOMPADDING',(0,0),(-1,-1),6)]))
    return KeepTogether([t]) if len(rows)<=9 else t

def requirement_rows():
    # Scope is Part3. A group requirement is never marked complete merely because
    # a model name appears in a handed-off metrics file.
    return [
      ['选题、背景与问题（p1,p2-3a）','Part3已覆盖','报告一、十一、十四；逻辑图','具体任务是首周预测与突破后短期表现解释。'],
      ['相关研究与技术综述（p1-2,p2-3b）','Part3已覆盖；需组级整合','报告十四，R1/R2及算法文档','本包文献支持路径与指标设计；整组分类研究需统一引用。'],
      ['数据收集与预处理为必做（p1-3,b）','组级衔接','固定v173源、资格与日历核验、原Stage1表','Part3核验并使用清洗数据；完整清洗构建程序仍应并入Part1提交。'],
      ['至少两类核心技术（p1-b至p2）','分类+聚类已衔接','Part2冻结分类；Part3 K-means及Ward比较','Part3独立承担聚类；不将多个分类器算作两种核心技术类别。'],
      ['至少一种课堂外进阶方法（p2-c）','已有Part2汇总证据；实现待合并','model_config与metrics_CDE含RF/HGB；报告十五附表','需要Part2训练代码及实际授课范围说明；Part3 K-means本身不满足此条。'],
      ['课程基线与进阶方法比较（p2-d）','已有汇总对照；训练复演未覆盖','原DT/KNN/GNB/RANK与RF/HGB汇总；报告附表','不根据D/E结果重新选模型；其他分类器无逐首预测，不能按画像比较它们。'],
      ['适当评价指标（p2-d）','Part3已覆盖','轮廓系数、ARI、最小组规模；召回、区间、混淆计数','区分聚类评价与分类评价，不使用Accuracy概括少数类能力。'],
      ['结果解释与局限（p2-d,3e）','Part3已覆盖','报告五至十二；类型×时点、TP/FN、误报随访','描述关联，不解释因果；特殊ID/日期组、短期窗口和小样本明确。'],
      ['报告完整要素（p2-3）','Part3已覆盖；不是整组终稿','动机、文献、方法、数据、实验、结论、局限均在报告','整组需合并Part1/2正文、贡献及统一参考文献。'],
      ['可复现源代码与说明（p2-3）','Part3已覆盖','中文注释ipynb；配套批处理代码、输入、依赖和校验','Notebook含完整计算与绘图代码；Part2分类训练源代码未提供。'],
      ['展示PPT、演示、个人贡献（p2-3,4）','待组级整合','本包12张可直接用于展示的PNG/SVG','本包未制作整组PPT；要求12分钟、每人4分钟、另2分钟问答。'],
      ['原创、独立贡献与加分（p1-a,p2-4）','需小组据实说明；不预判得分','固定窗口、冻结对接、特殊样本及误差诊断等项目设计','不能认证历史未复用；下载公开数据或使用现有库不自动构成加分。']]

def make_audit():
    rows=requirement_rows()
    pd.DataFrame(rows,columns=['requirement','status','evidence','boundary_or_remaining_work']).to_csv(ROOT/'audit/project_requirements_mapping.csv',index=False,encoding='utf-8-sig')
    text='课程要求对照与Part3交付边界\n控制文件：Fall 2026 Course Project 2；包内audit/Project_2_Requirements_2026.pdf。\n\n'
    for i,row in enumerate(rows,1):text+=f'{i}. {row[0]}\n状态：{row[1]}\n证据：{row[2]}\n边界：{row[3]}\n\n'
    text+='审核结论：Part3内容与课程要求相符，可作为聚类、结果分析与预测误差解释部分合并；不得把本包称为整组全部提交要求已经完成。进阶分类方法的完整实现、Part1/2训练清洗代码、整组PPT及真实贡献说明仍需整合。\n'
    text+='已执行Part3计算与独立重算，零趋势计数问题已在本交付版修正；Part2原19文件保持原样。\n'
    (ROOT/'audit/课程要求对照与交付边界.txt').write_text(text)
    return rows

def figures():
    data=pd.read_csv(ROOT/'figures/figure_index.csv')
    return {row.figure_id:row for row in data.itertuples(index=False)}

def add_figure(story,figs,key):
    row=figs[key]
    image_path=ROOT/row.png
    with PILImage.open(image_path) as image:w,h=image.size
    im=Image(str(image_path),width=WIDTH,height=WIDTH*h/w)
    caption=para(f'{key.replace("fig", "图")}　{row.title}。范围：{row.scope}。{row.caveat} 数据：{row.data_file}。',CAPTION)
    story.extend([Spacer(1,8),KeepTogether([im,Spacer(1,5),caption]),Spacer(1,6)])

class Pages(canvas.Canvas):
    def __init__(self,*args,**kwargs):super().__init__(*args,**kwargs);self.pages=[]
    def showPage(self):self.pages.append(dict(self.__dict__));self._startPage()
    def save(self):
        count=len(self.pages)
        for state in self.pages:
            self.__dict__.update(state)
            self.setStrokeColor(colors.HexColor('#D8E3E8'));self.line(18*mm,17*mm,192*mm,17*mm)
            self.setFont('ProjectCJK',8);self.setFillColor(colors.HexColor('#637C89'))
            self.drawString(18*mm,12*mm,'Part3 | Global Top50突破后的短期画像与预测边界')
            self.drawRightString(192*mm,12*mm,f'{self._pageNumber} / {count}')
            super().showPage()
        super().save()

def main():
    audit_rows=make_audit();figs=figures()
    source=(REPORT/'report_source.txt').read_text()
    if '中文注释.ipynb' not in source:
        source+='\n主代码交付：Part3_完整分析_中文注释.ipynb，包含中文解释、逐段注释、完整计算与可编辑绘图代码，已从上至下运行并保留表格和图形输出。code目录脚本用于批处理复现，不替代Notebook主交付。\n'
    (REPORT/'Part3_分析报告.txt').write_text(source)
    story=[para('Part 3',NOTE),para('歌曲突破后的短期路径\n与预测识别边界',TITLE),
           para('Global Top200日榜 | 2026-11-26 | 完整交付v1.1 | Part2保持原样',NOTE),
           para('Executive Summary / 摘要',H1),
           para('正式突破样本440个ID中，固定7天表现可描述为特殊高脱榜、门槛附近波动和一周持续三组。画像由337个开发期突破ID拟合，再为103个评估期突破ID分配；这是一套事后描述框架。[S1-S4]'),
           para('冻结模型对较早突破者的观察召回更高：2024年D8-D14为24/26，D22-D28为3/10；2025-2026年对应17/24与2/18。46个漏报中，21个归入持续型，16个实际连续7天Top50。[S4-S5]'),
           para('画像差异不能直接解释为模型学会了持续性；它与突破时点、首周特征同时变化。53个原误报中48个具有完整额外随访，5个在D29-D56才突破，仍不改变原预测标签。特殊日期、ID身份、小样本与短期窗口限制需随结论保留。[S4-S5]'),
           para('交付主代码为中文注释.ipynb，并包含完整输入、源代码、图形和课程要求对照。本包覆盖Part3；整组仍需合并Part1/2完整实现及展示材料。',NOTE)]
    add_figure(story,figs,'fig00_logic')
    story.append(PageBreak())
    sections=re.split(r'(?m)^([一二三四五六七八九十]+、[^\n]+)\n',source)
    figure_after={4:['fig01_K_selection','fig11_metric_correlation'],5:['fig02_four_dimensions','fig03_projections'],6:['fig04_daily_paths','fig05_prototypes'],7:['fig06_early_signals'],8:['fig07_recall_by_profile','fig08_recall_by_timing'],9:['fig09_TP_FN_early'],10:['fig10_delayed_followup']}
    source_map={1:'[S1-S2]',2:'[S1-S2]',3:'[S2-S4]',4:'[S3]',5:'[S4-S5]',6:'[S4-S5]',7:'[S1,S5]',8:'[S1,S4-S5]',9:'[S1,S4-S5]',10:'[S1-S2,S5]',11:'[S1-S5]',12:'[S1-S5]',13:'[S1-S5]',14:'[R1-R3]',15:'[S6]',16:'[S1-S6]'}
    for n in range(1,len(sections),2):
        number=(n+1)//2;heading=sections[n];body=sections[n+1]
        story.append(para(heading,H1));story.append(para('来源与计算：'+source_map.get(number,''),SOURCE_NOTE))
        lines=body.strip().splitlines();i=0
        while i<len(lines):
            line=lines[i].strip()
            if not line:i+=1;continue
            if re.search(r'\S\s{2,}\S',line):
                block=[]
                while i<len(lines) and re.search(r'\S\s{2,}\S',lines[i].strip()):
                    block.append(re.split(r'\s{2,}',lines[i].strip()));i+=1
                if len(block)>1:story.extend([table(block),Spacer(1,9)])
                else:story.append(para(' '.join(block[0])))
            else:story.append(para(line));i+=1
        for key in figure_after.get(number,[]):add_figure(story,figs,key)
        if number==15:
            story.append(PageBreak())
            story.append(para('Part2交接中课程基线与进阶候选的汇总对照',H1))
            metrics=pd.read_csv(ROOT/'data/part2_original/metrics_CDE.csv')
            m=metrics[metrics.family.isin(['DT','LR','RF','HGB'])&metrics.split.isin(['D','E'])]
            data=[['时期','模型','Precision','Recall','F1','AP']]+[[{'D':'2024','E':'2025-26'}[r.split],r.model_id,f'{r.precision:.3f}',f'{r.recall:.3f}',f'{r.f1:.3f}',f'{r.ap:.3f}'] for r in m.itertuples()]
            story.append(table(data,[WIDTH*p for p in [.14,.22,.16,.16,.16,.16]]))
            story.append(para('原样引用Part2的metrics_CDE.csv，非本包重新训练结果。进阶模型并不保证每项指标更优：例如后一期HGB召回0.509高于LR的0.439，但Precision为0.349低于0.417，F1为0.414低于0.427。主模型仍为冻结LR_06；没有按回溯结果重新选模型。',NOTE))
            story.append(para('逐条课程对照',H1))
            story.append(table([['课程要求','当前覆盖与剩余工作']]+[[r[0],r[1]+'。'+r[3]] for r in audit_rows],[WIDTH*.37,WIDTH*.63]))
    story.extend([para('来源索引',H1),
      para('[S1] data/part2_original：原19个交接文件；提供研究资格、标签、历史时期、主模型逐首分值与预测，以及其他模型汇总。',NOTE),
      para('[S2] data/source/Spotify_expanded_v173.zip：固定Global Top200原始日榜；data/stage1保留一致的特征与资格表。来源、版本和声明许可见references。',NOTE),
      para('[S3] results/clustering：开发期四指标、K比较、抽样稳定性、相关性、敏感性与冻结中心。',NOTE),
      para('[S4] results/linkage：440个实际突破画像、1650条冻结预测连接、画像召回与输入特征比较。',NOTE),
      para('[S5] results/paths与audit/validation：逐日画像、首周关联、按突破时距召回、额外随访和独立原始榜单重算。',NOTE),
      para('[S6] audit/Project_2_Requirements_2026.pdf：2026课程要求，控制本次课程覆盖核查；2025旧版未作为标准。',NOTE)])
    target=REPORT/'Part3_分析报告.pdf'
    doc=SimpleDocTemplate(str(target),pagesize=(210*mm,297*mm),leftMargin=18*mm,rightMargin=18*mm,topMargin=17*mm,bottomMargin=23*mm,
       title='Part3：回溯路径分析、数据画像与预测结果对比',author='Part3 Project Analysis')
    doc.build(story,canvasmaker=Pages)
    print('Built',target.name,'and course requirement mapping.')

if __name__=='__main__':main()
