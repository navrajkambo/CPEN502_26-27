"""Rebuild the Part 3 draft and figures from saved data, without changing runs.

Uses stdlib OOXML with the user's Word template, plus numpy/matplotlib.
Run from the project root with .venv/Scripts/python.exe.
"""
import base64
import copy
import csv
import hashlib
import html
import json
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
from xml.etree import ElementTree as E

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from NNAgent import NNAgent
from NNInterface import Layer
from BaseInterface import ACTIV

REPORT = HERE / '[kambo-navraj]_[23152151]_CPEN502_Part_[3].docx'
FIGS = HERE / 'report_figures'
FIGS.mkdir(exist_ok=True)
W = 'http://schemas.openxmlformats.org/wordprocessingml/2006/main'
R = 'http://schemas.openxmlformats.org/officeDocument/2006/relationships'
NS = {'w': W}
for prefix, uri in [('w', W), ('r', R), ('m', 'http://schemas.openxmlformats.org/officeDocument/2006/math'),
                    ('wp', 'http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing'),
                    ('a', 'http://schemas.openxmlformats.org/drawingml/2006/main'),
                    ('pic', 'http://schemas.openxmlformats.org/drawingml/2006/picture')]:
    E.register_namespace(prefix, uri)


def read_csv(p):
    with p.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def stats(rows):
    n = len(rows)
    return dict(n=n, wins=sum(r['outcome'] == 'win' for r in rows),
                win=100*sum(r['outcome'] == 'win' for r in rows)/n,
                reward=float(np.mean([float(r['reward']) for r in rows])))


def rolling(x, n=200):
    a = np.asarray(x, float)
    c = np.r_[0., np.cumsum(a)]
    return (c[n:] - c[:-n])/n


BASE = ROOT / 'training/qlearning-nn-bipolarsigmoid'
SELECTED = BASE / '5-64-64-6/n0.001/m0.0/nn_pretrained.npz'
RUNROOT = SELECTED.parent / 'e0.25'
pre = {}
random = {}
audit = []
for gamma, suffix in [(0., 'gamma0'), (.5, 'gamma0.5'), (.95, '')]:
    for group, folder in [('pretrained', RUNROOT/suffix), ('random', RUNROOT/'random/seed42'/f'gamma{gamma:g}')]:
        p = folder/'nn_online.npz'
        if not p.exists():
            continue
        with np.load(p, allow_pickle=False) as d:
            meta = json.loads(str(d['metadata'].item()))
        run = dict(path=p, meta=meta)
        for name, f in [('train', p.with_suffix('.csv')), ('eval', p.with_name('nn_online_evaluation.csv'))]:
            if f.exists():
                rows = read_csv(f)
                if rows:
                    run[name] = rows
                    audit.append(dict(group=group, gamma=gamma, phase=name, source=str(f.relative_to(ROOT)),
                                      sha256=hashlib.sha256(f.read_bytes()).hexdigest(), **stats(rows)))
        (pre if group == 'pretrained' else random)[gamma] = run

# Use the original completed no-replay run as the paired train/eval baseline.
replay = {1: pre[.95]}
for replay_n in (10, 50):
    checkpoint = RUNROOT / f'replay/pretrained/seed42/gamma0.95/numpy/replay{replay_n}/nn_online.npz'
    with np.load(checkpoint, allow_pickle=False) as saved:
        metadata = json.loads(str(saved['metadata'].item()))
        assert metadata['replay_size'] == replay_n and metadata['gamma'] == .95
        assert all(np.isfinite(saved[key]).all() for key in saved.files if key.startswith('weight_'))
    run = dict(path=checkpoint, meta=metadata)
    for phase, source in [('train', checkpoint.with_suffix('.csv')),
                          ('eval', checkpoint.with_name('nn_online_evaluation.csv'))]:
        run[phase] = read_csv(source)
        assert len(run[phase]) == 20000
        audit.append(dict(group='replay_pretrained', replay_size=replay_n, gamma=.95, phase=phase,
                          source=str(source.relative_to(ROOT)),
                          sha256=hashlib.sha256(source.read_bytes()).hexdigest(), **stats(run[phase])))
    replay[replay_n] = run

# Verify that the action audit still describes these exact saved checkpoints.
policy_audit = json.loads((HERE / 'action_audit/policy_action_audit.json').read_text(encoding='utf-8'))
for model in policy_audit['models'].values():
    assert hashlib.sha256((ROOT / model['source']).read_bytes()).hexdigest() == model['sha256']

agent = NNAgent(hiddenNodes=[Layer(64, ACTIV.kBipolar), Layer(64, ACTIV.kBipolar)])
agent.loadWeights(SELECTED)
agent.network.loadTrainingSet(ROOT/'training/qlearning/cappeeler.npz', arena_size=agent.arena_size, min_updates=5)
samples = agent.network.trainingSet['LUT']
errors = []
for x, y in samples.items():
    agent.network.inputs = np.array(x)
    errors.extend(agent.network.fwdProp()-y)
half_sse = float(.5*np.square(errors).sum())
rmse = float(np.sqrt(np.mean(np.square(errors))))
example_x = min(samples, key=lambda x: np.linalg.norm(np.array(x)-[.275, 0, 1, .85, .85]))
agent.network.inputs = np.array(example_x)
example_prediction = agent.network.fwdProp().copy()
example_target = samples[example_x]


def save_figure(fig, name):
    p = FIGS / (name+'.png')
    fig.savefig(p, dpi=220, bbox_inches='tight')
    fig.savefig(p.with_suffix('.pdf'), bbox_inches='tight')
    plt.close(fig)
    return p


plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False})
fig, axes = plt.subplots(3, 1, figsize=(9, 6.5))
def box(ax, x, y, text, width=.25):
    ax.add_patch(FancyBboxPatch((x,y),width,.34,boxstyle='round,pad=.015',fc='#edf2f7',ec='#24415d'))
    ax.text(x+width/2,y+.17,text,ha='center',va='center',fontsize=10)
def arrow(ax, start, end):
    ax.annotate('',xy=end,xytext=start,arrowprops={'arrowstyle':'->','color':'#24415d'})
for ax in axes:
    ax.set(xlim=(0,1.05),ylim=(0,1));ax.axis('off')
axes[0].set_title('Option 1: one network, state + selected action → one Q-value',loc='left',fontsize=11)
box(axes[0],.02,.35,'State x(s)\n+ action encoding');box(axes[0],.40,.35,'Shared neural net');box(axes[0],.78,.35,'Q(s, a)',.19)
arrow(axes[0],(.28,.52),(.38,.52));arrow(axes[0],(.67,.52),(.76,.52))
axes[1].set_title('Option 2: one network, state → all six Q-values (selected)',loc='left',fontsize=11)
box(axes[1],.02,.35,'5 continuous inputs');box(axes[1],.40,.35,'64 → 64\nbipolar hidden layers');box(axes[1],.78,.35,'6 linear outputs',.19)
arrow(axes[1],(.28,.52),(.38,.52));arrow(axes[1],(.67,.52),(.76,.52))
axes[2].set_title('Option 3: separate state → Q network for each action',loc='left',fontsize=11)
box(axes[2],.02,.35,'Same state x(s)');box(axes[2],.40,.35,'NN₁, NN₂, …, NN₆');box(axes[2],.78,.35,'Q₁, Q₂, …, Q₆',.19)
arrow(axes[2],(.28,.52),(.38,.52));arrow(axes[2],(.67,.52),(.76,.52))
fig.tight_layout(); arch_fig=save_figure(fig,'architectures')

fig, axes = plt.subplots(2,1,figsize=(7.2,8.2))
architectures=['5-128-6','5-64-64-6']
training_summary=read_csv(HERE/'comparisons/training_summary.csv')
for ax, architecture in zip(axes.flat,architectures):
    for row in training_summary:
        if row['architecture'] != architecture:continue
        rows=read_csv(BASE/row['source'])
        ax.plot([float(x['epoch']) for x in rows],[float(x['half_total_squared_error']) for x in rows],
                label=f"η={row['learning_rate'] or 'legacy'}, m={row['momentum'] or 'legacy'}",lw=1)
    ax.axhline(.05,color='black',ls='--',lw=.8)
    ax.set(title=architecture,xlabel='Epoch',ylabel='Half total squared error',yscale='log')
    ax.grid(alpha=.2);ax.legend(fontsize=9,ncol=2,loc='upper right')
fig.tight_layout(); offline_fig=save_figure(fig,'offline_hyperparameters')

def curve_figure(groups, name, title):
    fig, axes=plt.subplots(2,1,figsize=(9,6),sharex=True)
    for label, rows in groups:
        if len(rows)<200:continue
        x=np.arange(200,len(rows)+1)
        axes[0].plot(x,rolling([100*(r['outcome']=='win') for r in rows]),label=label,lw=1.1)
        axes[1].plot(x,rolling([float(r['reward']) for r in rows]),label=label,lw=1.1)
    axes[0].set(title=title,ylabel='Win rate, last 200 rounds (%)',ylim=(0,102))
    axes[1].set(ylabel='Mean reward, last 200 rounds',xlabel='Recorded evaluation round' if name == 'replay_evaluation' else 'Recorded training round')
    for ax in axes:ax.grid(alpha=.2)
    axes[0].legend(fontsize=9)
    fig.tight_layout();return save_figure(fig,name)

online_fig=curve_figure([('γ=0.95, pretrained',pre[.95]['train'])],'online_baseline','Online Q-learning from pretrained weights')
gamma_fig=curve_figure([(f'γ={g:g}',r['train']) for g,r in pre.items() if 'train' in r],'gamma_pretrained','Discount factors: pretrained initialization')
random_fig=curve_figure([(f'γ={g:g}',r['train']) for g,r in random.items() if len(r.get('train',[]))>=20000],
                        'gamma_random','Discount factors: random initialization, seed 42 (completed runs)')
evaluated_random={g:r for g,r in random.items() if len(r.get('eval',[]))>=20000}
random_eval_fig=None
if evaluated_random:
    fig, axes=plt.subplots(2,1,figsize=(7.2,5.6),sharex=True)
    labels=[f'γ={g:g}' for g in sorted(evaluated_random)]
    for ax,key,ylabel in zip(axes,['win','reward'],['Evaluation win rate (%)','Evaluation mean reward']):
        values=[stats(evaluated_random[g]['eval'])[key] for g in sorted(evaluated_random)]
        bars=ax.bar(labels,values,color=['#406c94','#57905b','#b07835'][:len(values)])
        ax.bar_label(bars,labels=[f'{v:.3f}' if key=='win' else f'{v:.2f}' for v in values],padding=3,fontsize=10)
        ax.set_ylabel(ylabel);ax.margins(y=.18);ax.grid(axis='y',alpha=.2)
    axes[0].set_title('Frozen evaluation against Tracker — random seed 42')
    fig.tight_layout();random_eval_fig=save_figure(fig,'gamma_random_evaluation')

replay_training_fig = curve_figure(
    [(f'n={n}' + (' (original no-replay baseline)' if n == 1 else ''), run['train'])
     for n, run in replay.items()], 'replay_training',
    'Experience replay against Tracker: pretrained initialization, gamma=0.95')
replay_evaluation_fig = curve_figure(
    [(f'n={n}' + (' (original no-replay baseline)' if n == 1 else ''), run['eval'])
     for n, run in replay.items()], 'replay_evaluation',
    'Frozen evaluation against Tracker after replay training')

# Preserve original report bytes before replacing the Part 2 copy.
backup = HERE / 'Part3_original_template.docx.bak'
if not backup.exists():backup.write_bytes(REPORT.read_bytes())
with ZipFile(backup) as z:package={n:z.read(n) for n in z.namelist()}
original_doc=E.fromstring(package['word/document.xml'])
sect=copy.deepcopy(original_doc.find('.//w:body/w:sectPr',NS))
doc=E.Element('{'+W+'}document');body=E.SubElement(doc,'{'+W+'}body')
blocks=[]
rels=E.fromstring(package['word/_rels/document.xml.rels'])
rel_ns='http://schemas.openxmlformats.org/package/2006/relationships'
images={}; figure_count=0; table_count=0

def node(parent, name, text=None, **attrs):
    e=E.SubElement(parent,'{'+W+'}'+name,{'{'+W+'}'+k:str(v) for k,v in attrs.items()})
    if text is not None:e.text=text
    return e

def paragraph(text='',style='Normal',size=None,bold=False,center=False):
    p=node(body,'p');pr=node(p,'pPr');node(pr,'pStyle',val=style)
    if center:node(pr,'jc',val='center')
    r=node(p,'r')
    if size or bold:
        rp=node(r,'rPr')
        if size:node(rp,'sz',val=int(size*2))
        if bold:node(rp,'b')
    node(r,'t',text).set('{http://www.w3.org/XML/1998/namespace}space','preserve')
    return p

def p(text):
    paragraph(text);blocks.append('<p>'+html.escape(text)+'</p>')

def heading(text, level=1):
    paragraph(text,f'Heading{level}');blocks.append(f'<h{level}>{html.escape(text)}</h{level}>')

def pagebreak():
    r=node(node(body,'p'),'r');node(r,'br',type='page');blocks.append('<div class="pagebreak"></div>')

def field(p, instruction, cached='1'):
    r=node(p,'r');node(r,'fldChar',fldCharType='begin')
    r=node(p,'r');node(r,'instrText',instruction).set('{http://www.w3.org/XML/1998/namespace}space','preserve')
    node(node(p,'r'),'fldChar',fldCharType='separate')
    node(node(p,'r'),'t',cached);node(node(p,'r'),'fldChar',fldCharType='end')

def caption(text, kind='Figure'):
    global figure_count,table_count
    if kind=='Figure':figure_count+=1;number=figure_count
    else:table_count+=1;number=table_count
    q=paragraph(kind+' ','Caption');field(q,' SEQ '+kind+' \\* ARABIC ',str(number));node(node(q,'r'),'t',' — '+text)
    blocks.append(f'<p class="caption">{kind} {number} — {html.escape(text)}</p>')

def equation(text):
    q=node(body,'p');pr=node(q,'pPr');node(pr,'jc',val='center')
    m='http://schemas.openxmlformats.org/officeDocument/2006/math'
    eq=E.SubElement(q,'{'+m+'}oMath');rr=E.SubElement(eq,'{'+m+'}r');E.SubElement(rr,'{'+m+'}t').text=text
    blocks.append('<p class="equation">'+html.escape(text)+'</p>')

def table(headers, rows, title):
    caption(title,'Table')
    tb=node(body,'tbl');pr=node(tb,'tblPr');node(pr,'tblStyle',val='TableGrid');node(pr,'tblW',w=0,type='auto')
    for i,row in enumerate([headers]+rows):
        tr=node(tb,'tr')
        if i==0:node(node(tr,'trPr'),'tblHeader')
        for text in row:
            tc=node(tr,'tc');cp=node(tc,'tcPr');node(cp,'tcW',w=int(9500/len(headers)),type='dxa')
            if i==0:node(cp,'shd',fill='E8EEF4')
            q=node(tc,'p');pp=node(q,'pPr');node(pp,'spacing',before=35,after=35)
            rr=node(q,'r');rp=node(rr,'rPr');node(rp,'sz',val=20)
            if i==0:node(rp,'b')
            node(rr,'t',str(text))
    blocks.append('<table><thead><tr>'+''.join('<th>'+html.escape(str(x))+'</th>' for x in headers)+'</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+html.escape(str(x))+'</td>' for x in row)+'</tr>' for row in rows)+'</tbody></table>')

def image(path, title):
    from PIL import Image
    w,h=Image.open(path).size
    cx=int(6.4*914400);cy=int(cx*h/w)
    key=f'rIdReportImage{len(images)+1}';target=f'media/report_{len(images)+1}.png'
    images['word/'+target]=path.read_bytes()
    E.SubElement(rels,'{'+rel_ns+'}Relationship',Id=key,Type=R+'/image',Target=target)
    q=node(body,'p');pr=node(q,'pPr');node(pr,'keepNext');node(pr,'jc',val='center')
    drawing=node(node(q,'r'),'drawing')
    fragment=f'''<wp:inline xmlns:wp="http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing" xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" xmlns:pic="http://schemas.openxmlformats.org/drawingml/2006/picture" xmlns:r="{R}"><wp:extent cx="{cx}" cy="{cy}"/><wp:docPr id="{100+len(images)}" name="{html.escape(title,quote=True)}" descr="{html.escape(title,quote=True)}"/><a:graphic><a:graphicData uri="http://schemas.openxmlformats.org/drawingml/2006/picture"><pic:pic><pic:nvPicPr><pic:cNvPr id="0" name="figure.png"/><pic:cNvPicPr/></pic:nvPicPr><pic:blipFill><a:blip r:embed="{key}"/><a:stretch><a:fillRect/></a:stretch></pic:blipFill><pic:spPr><a:xfrm><a:off x="0" y="0"/><a:ext cx="{cx}" cy="{cy}"/></a:xfrm><a:prstGeom prst="rect"><a:avLst/></a:prstGeom></pic:spPr></pic:pic></a:graphicData></a:graphic></wp:inline>'''
    drawing.append(E.fromstring(fragment))
    blocks.append('<img alt="'+html.escape(title,quote=True)+'" src="data:image/png;base64,'+base64.b64encode(path.read_bytes()).decode()+'">')
    caption(title)

def note(text):
    paragraph('DRAFT — '+text,bold=True)
    blocks.append('<p class="pending"><b>DRAFT — </b>'+html.escape(text)+'</p>')


# Cover uses the Part 2 typography and page dimensions, with Part 3 content.
for _ in range(4):paragraph('')
paragraph('CPEN 502: Architecture for Learning Systems','Title',center=True)
paragraph('ASSIGNMENT #3 — Reinforcement Learning with Backpropagation','Subtitle',center=True)
paragraph('Navraj Singh Kambo',center=True);paragraph('Student number: 23152151',center=True)
paragraph('Working draft — completed experiments only',center=True)
blocks.append('<div class="cover"><h1>CPEN 502: Architecture for Learning Systems</h1><h2>Assignment #3</h2><p>Reinforcement Learning with Backpropagation</p><p>Navraj Singh Kambo · 23152151</p><p>Working draft — completed experiments only</p></div>')
pagebreak()
heading('Table of Contents')
field(paragraph(),' TOC \\o "1-3" \\h \\z \\u ','Update this field in Word to generate page numbers.')
blocks.append('<p>Introduction · Question 5(a) · Question 5(b) · Question 6(a) · Question 6(b) · Question 6(c) · References · Appendix</p>')
heading('Table of Figures',2);field(paragraph(),' TOC \\h \\z \\c "Figure" ','Update field in Word.')
pagebreak()
heading('Introduction')
p('This report replaces CapPeeler’s tabular Q-function with a custom feedforward neural network. I first trained the network on the saved Part 2 look-up table (LUT), then used temporal-difference (TD) updates during battle. The experiments compare offline learning parameters, network architectures, and discount factors. Win rate and accumulated round reward measure battle performance.')
note('Question 6(c) now includes completed replay training and frozen evaluations for n = 1, 10 and 50. The behaviour discussion combines qualitative battle observations with a reproducible audit of saved policy action values and stored replay selections. The author confirmed that the same opponent and battle settings were used for every experiment; these settings are not embedded in the CSVs.')
heading('Implementation and common battle settings',2)
p('The enemy robot is Tracker in both Part 2 and Part 3, as confirmed by the author. Part 3 reports CapPeeler versus Tracker, using the 800 × 600 arena recorded in the checkpoints. Comparisons should keep the same Tracker version and battle rules; the CSVs do not record those details.')
p('The six actions are forward, backward, left, right, fire, and face enemy. Each selected action lasts five ticks. Radar scanning and gun tracking remain independent of the learned action choice. FIRE requests a power-3 bullet only when the target is fresh, the gun error is at most 10 degrees, and own energy exceeds 3. A scan remains fresh for 30 ticks. There is no hand-coded dodging or orbiting policy.')
table(['Event','Reward'],[['Bullet hits opponent','+10'],['Hit by bullet','−10'],['Hit wall','−5'],['Collide with bot','−3'],['Win round','+100'],['Lose round','−100']],'Intermediate and terminal rewards used in the recorded NN runs')
p('The NN uses raw observations transformed into five continuous inputs. Unlike LUT indexing, the live NN path does not replace observations with state-bin indices. With an 800 × 600 arena, its diagonal is 1000; energy is scaled by 100. Sine and cosine encode bearing without a discontinuity at ±180 degrees.')
equation('x(s) = [ d / √(W² + H²), sin(θ), cos(θ), Eown / 100, Eenemy / 100 ]')
table(['State variable','Reason for including it'],[
    ['Distance to Tracker','Distinguishes close and long-range engagements, affecting movement choices and bullet travel time.'],
    ['Bearing to Tracker','Indicates the target direction relative to the tank, supporting turn and face-enemy decisions. Sine/cosine preserve angular continuity.'],
    ['Own energy','Describes remaining survival and firing resources. Firing also depends on a fixed energy safety condition.'],
    ['Tracker energy','Describes the opponent’s remaining health, allowing action preferences to depend on its condition.']
], 'Reasons for the four observed state variables and five continuous NN inputs')
p('These variables form a compact description of the engagement, rather than a complete description of the battle. Opponent velocity, bullet positions and wall distance are omitted. The same encoded observation can therefore arise in situations with different future outcomes; the state representation has partial observability.')
p('Quantization was needed in Part 2 because a LUT requires a separate entry for each represented state-action combination. Exact real-valued distance, bearing and energy observations would produce an impractically large set of keys with little exact-state revisitation. Binning these variables into 3 × 4 × 3 × 3 combinations gives 108 state rows and 648 Q-values. More bins would increase memory and the data needed to visit each entry, whereas fewer bins merge situations that may require different actions. The NN uses continuous inputs and a fixed set of shared weights, so live observations no longer need this quantization.')
p('A neural network shares weights across states, which allows interpolation between observed states and reduces dependence on a large quantized table. The disadvantage is interference: updating one state-action pair can alter predictions elsewhere. Nonlinear approximation and changing bootstrap targets can also make online learning unstable [1].')
pagebreak()
heading('Question 5 — Neural approximation of the Q-function')
heading('Question 5(a) — Three architecture options',2)
image(arch_fig,'Three ways to approximate the six-action Q-function')
p('Option 1 takes the state and an encoded action as inputs and produces one Q-value. A one-hot action representation would give 11 inputs here: five state features plus six action indicators. Greedy action selection requires evaluating each candidate action. This design shares parameters across actions but introduces an action-encoding choice.')
p('Option 2 takes only the state and produces one Q-value for every action. I selected this architecture because all six action values are obtained in one forward pass, which also supplies the maximum next-state value required by Q-learning. The selected network is [5, 64, 64, 6], with bipolar sigmoid hidden activations and linear outputs. The outputs must represent unrestricted Q-values, including negative values.')
p('Option 3 uses six separate networks, one per action. Each network maps the state to a scalar Q-value. This reduces direct parameter sharing between actions, but requires maintaining six sets of weights and evaluating six networks for greedy selection. The selected shared network instead uses 4,934 trainable parameters, including biases.')
heading('Question 5(b) — Offline training from the LUT',2)
p('The saved LUT has 108 state rows and six action values per row. Offline examples use a representative continuous observation for each retained bin combination: distances 75, 275 and 700; bearings 0, −90, 180 and 90 degrees; and energies 15, 50 and 85. A row is retained only when every action has at least five recorded updates. This produces 76 training states and 456 scalar Q-value targets. These bin representatives are used to recover static examples from the LUT; live observations remain continuous.')
p('I used the same five-feature encoder for the LUT examples and battle observations. Offline training minimizes half the total squared error over all retained targets. An epoch visits the training examples and then measures the error using a forward pass over the full static set. The stopping threshold is E ≤ 0.05, rather than RMSE ≤ 0.05.')
equation('E = ½ Σs Σa [ QLUT(s, a) − Q̂(s, a; w) ]²')
image(offline_fig,'Offline error against epoch for representative architectures, learning rates η, and momentum m; dashed line is E = 0.05')
p('I first used a single hidden layer of 32 bipolar neurons. Its recorded error remained near 173.58 after 1,020,000 epochs. Increasing capacity to 128 neurons allowed the LUT fit to reach the threshold. At η = 0.0005, momentum reduced the epochs to threshold from 24,190 (m = 0) to 13,769 (m = 0.3) and 13,250 (m = 0.5). At η = 0.005, the 128-neuron runs reached threshold faster, although faster fitting alone did not establish better battle performance.')
table(['Network','η','m','Epoch at E ≤ 0.05'],[['5-128-6','0.0005','0','24,190'],['5-128-6','0.0005','0.3','13,769'],['5-128-6','0.005','0.1','2,259'],['5-64-64-6','0.0005','0','7,910'],['5-64-64-6','0.0005','0.5','3,106'],['5-64-64-6','0.001','0','2,339'],['5-64-64-6','0.001','0.1','3,429'],['5-128-128-6','0.0007','0.1','991']],'Selected offline hyperparameter trials from the saved histories')
p('For [5, 64, 64, 6], η = 0.001 with no momentum reached threshold in 2,339 epochs, compared with 3,429 and 3,357 epochs for momentum 0.1 and 0.2. A trial at η = 0.005 ended after 100 epochs at a large error and did not demonstrate convergence. Some other trials were stopped before reaching threshold; these histories should not be described as proof that their settings can never converge. Epoch counts also do not measure wall-clock training cost across different architectures.')
p('I selected [5, 64, 64, 6], η = 0.001 and m = 0 as the working model because it fitted the LUT and had the strongest recorded pretrained battle evaluation. A larger [5, 128, 128, 6] model fitted in fewer epochs, but had a lower win rate in its evaluated checkpoint. Each architecture was evaluated using a particular fitted model, so architecture and training history are not independently isolated by this comparison.')
table(['Network','Evaluation rounds','Win rate','Mean reward'],[['5-32-6','1,000','46.2%','−5.31'],['5-128-6','1,000','65.2%','38.18'],['5-256-6','1,000','28.5%','−59.34'],['5-64-64-6','1,000','94.8%','121.14'],['5-128-128-6','1,000','91.5%','112.27']],'Pretrained saved-model evaluations with greedy actions and learning disabled')
image(HERE/'comparisons/evaluation_summary.png','CapPeeler versus Tracker: battle performance of the saved pretrained network checkpoints')
p('The selected checkpoint was re-evaluated directly against the 456 LUT targets when preparing this draft. This reproduces the saved final offline error and gives the following RMS error in Q-value units:')
equation(f'RMSE = √[ 2E / (76 × 6) ] = √[ 2 × {half_sse:.11f} / 456 ] = {rmse:.8f}')
p('The small training error measures agreement with the retained LUT examples. It is not a held-out test error and does not guarantee a good policy at all continuous observations. The poor evaluation of the well-fitted 256-neuron checkpoint is an example of why battle measurements are also needed.')
heading('Concrete LUT and neural Q-values',3)
p('For one retained example, Tracker is 275 units away at a bearing of 0 degrees, and both tanks have energy 85. Its normalized input is [0.275, 0, 1, 0.85, 0.85]. The table compares the actual saved Part 2 LUT targets with the selected offline network’s predictions; these are Q-value estimates, not probabilities or guaranteed returns.')
action_names=['Forward','Backward','Left','Right','Fire','Face enemy']
table(['Action','LUT Q-value','NN Q-value','NN − LUT'],
      [[name,f'{target:.5f}',f'{prediction:.5f}',f'{prediction-target:+.5f}']
       for name,target,prediction in zip(action_names,example_target,example_prediction)],
      'Actual Q-values for one state against Tracker')
p('Both the LUT and the network select LEFT greedily in this example: the maximum values are approximately 50.23348 and 50.23332, respectively. This is a concrete example of policy agreement at a training state; it does not establish agreement at every continuous battle state.')
pagebreak()
heading('Question 6 — Online reinforcement learning')
heading('Question 6(a) — Performance metrics and exploration',2)
p('I use two metrics: win rate, computed as wins divided by recorded completed rounds, and mean accumulated round reward. The reward is the undiscounted sum of the implemented event rewards, even when the TD update uses a nonzero discount factor. Draws contribute to the denominator but are not wins. The report comparison curves use full 200-round rolling windows to make the longer runs readable; the original per-run plots use 50-round windows.')
p('A frozen evaluation means testing saved weights with learning turned off. The robot also takes no random exploratory actions during this evaluation. It is different from training, where the weights continue to change.')
p('The baseline starts from the selected pretrained model and uses Q-learning with γ = 0.95, η = 0.001 and momentum 0. Its initial exploration probability is 0.25 and decreases linearly to zero at 7,000 completed episodes. Before that cutoff, the schedule also forces ten greedy rounds every 200 rounds. Learning remains enabled during these short greedy windows and after exploration permanently ends.')
equation('y = r + γ maxa′ Q̂(s′, a′; w),     δ = y − Q̂(s, a; w)')
equation('w ← w + η δ ∇w Q̂(s, a; w)     (terminal target: y = r)')
p('The target is held fixed for each backpropagation. The next-state prediction is computed first; the final forward pass before backpropagation is for the current state, so the cached activations match the example being trained. Only the chosen action’s output target differs from its current prediction. Shared hidden weights can nevertheless alter other action values.')
image(online_fig,'CapPeeler versus Tracker: baseline online training from pretrained weights; learning continues throughout')
rows=pre[.95]['train']
table(['Period','Rounds','Win rate','Mean reward'],[[label,f'{len(a):,}',f'{stats(a)["win"]:.2f}%',f'{stats(a)["reward"]:.2f}'] for label,a in [('First 1,000',rows[:1000]),('All training',rows),('Last 1,000',rows[-1000:]),('Frozen evaluation',pre[.95]['eval'])]],'Online baseline training progress and separate frozen evaluation')
p('The baseline improves from a 45.3% win rate in the first 1,000 rounds to 97.1% in the final 1,000. A separate 20,000-round greedy evaluation of the saved network achieves 97.82% wins and a mean reward of 140.85. Training curves include both policy improvement and the effect of taking fewer exploratory actions; they cannot separate those effects on their own. Stable late win rates support strong measured performance against the chosen opponent, rather than a proof that the neural Q-function has converged everywhere.')
p('CSV epsilon values are recorded after the end-of-round schedule update, and therefore describe the next round’s probability. For exact classification of greedy windows, the schedule must be evaluated at episode − 1. The comparison figures above plot outcomes and reward by recorded row, which avoids treating a restarted game’s round number as a reset of training progress.')
heading('Observed behaviour and how CapPeeler wins',3)
p('When observing the trained winning policy against Tracker, I found that CapPeeler remained stationary and repeatedly fired. It appeared to acquire the target almost immediately at the start of the round and began shooting while Tracker tried to close the distance. The observed strategy was therefore stationary firing against an approaching opponent, rather than an evasive or orbiting movement pattern. These are qualitative observations supplied by the author; no observation sample count, action-frequency measurements or trajectories were recorded, and the observation was not separately identified for every gamma and replay checkpoint.')
p('In the battles I watched, Tracker moved towards CapPeeler in an approximately straight line. CapPeeler could therefore wait in place and shoot while Tracker approached. The programmed gun tracking kept the turret pointed at Tracker. This helps explain why the network preferred shooting instead of moving. I did not check that Tracker always behaves this way, and the results do not show that the network predicts its approach. They show that repeatedly choosing FIRE works well against the behaviour I observed.')
p('It is important to separate programmed control from learned choices. Radar scanning and gun tracking are programmed independently of the network. The network therefore did not learn the rapid target acquisition or aiming. It chooses between the six actions, including FIRE and the movement actions. In the observed winning policy, it favours shooting while the programmed tracking points the gun at Tracker. Staying stationary is the result of these choices; there is no separate stay-still action.')
p('This helps explain the high win rate against Tracker: CapPeeler can shoot while Tracker approaches. Bullet hits and round wins earn positive rewards, so successful repeated shooting matches the reward design. A complicated movement pattern was not needed to win most of these battles. However, these results do not show that staying still is always best, or that it would work against an opponent that moves or attacks differently.')
p('The baseline won 97.82% of evaluation rounds, leaving only 2.18 percentage points before a perfect win rate. There was therefore little room for replay to improve the final win rate against Tracker. The stationary shooting strategy may already be close to its best performance in these battles. However, this does not prove it is the best possible policy: another approach might learn faster, earn more reward or work better against a different opponent.')
p('The behavioural evidence complements the win-rate and reward curves. The strong frozen evaluations show that the winning checkpoint is effective against Tracker; the observed stationary firing explains the visible form of that success. A saved-policy audit below adds action-level evidence for the baseline and replay checkpoints. The author also observed that the failed n = 50 policy stopped shooting. These observations and the stored selections provide more information than win rates alone, although complete battle action traces were not recorded.')
heading('Saved-policy action audit and Part 2 comparison',3)
p('To distinguish a learned action preference from an execution problem, I inspected the Part 2 LUT, the offline-pretrained network, the final online baseline, and the final n = 10 and n = 50 networks without updating them. The audit evaluates greedy action choices over 2,700 equally weighted observations: nine distances (50, 100, 150, 275, 400, 550, 700, 850 and 1000), twelve bearings spaced by 30 degrees, and five values (10, 30, 50, 85 and 100) for each energy. These combinations are a diagnostic grid, not a distribution of visited battle states; some may not be physically reachable. Exact ties share weight equally, matching the expected random tie-breaking rule. The checkpoint hashes are recorded and checked when rebuilding this report.')
models=policy_audit['models']
table(['Saved policy','Forward','Backward','Left','Right','Fire','Face enemy'],
      [[label]+[f'{model["grids"]["Continuous grid"]["greedy_share_percent"][name]:.2f}%' for name in ['FORWARD','BACKWARD','LEFT','RIGHT','FIRE','FACE_ENEMY']]
       for label,model in models.items()], 'Greedy action shares on the same 2,700-state diagnostic grid; these are not battle execution frequencies')
p('The Part 2 LUT and offline-pretrained network both choose all six actions somewhere on this grid. The final online baseline instead chooses FIRE everywhere sampled. The n = 10 model chooses FIRE for 93.59% of grid states and LEFT for 6.41%, with no forward or backward choices on this grid. LEFT turns the body in place; it does not command forward translation. Thus the saved predictions support shooting-dominated policies rather than a learned movement pattern. The grid does not prove that any action is impossible outside the sampled inputs.')
counts=models['Part 2 LUT']['historical_update_counts']
table(['Part 2 action','Recorded LUT updates'],[[name.replace('_',' ').title(),f'{count:,}'] for name,count in counts.items()], 'Historical Part 2 LUT update counts by action; includes exploratory training')
p('Part 2 recorded updates for every action, including 54,221 FORWARD, 60,662 BACKWARD and 187,547 FIRE updates. These are historical state-action learning counts, not a frozen-policy action-frequency measurement or a count of successful physical movements and bullets. They nevertheless show that training included actions other than firing. The subsequent firing-dominated online network is therefore a change in action preference, rather than evidence that the action set always contained only FIRE.')
table(['Checkpoint','Stored recent selections'],[
    ['Replay n = 10', ', '.join(f'{count} {name}' for name,count in models['Replay n=10']['stored_replay_selections'].items() if count)],
    ['Replay n = 50', ', '.join(f'{count} {name}' for name,count in models['Replay n=50']['stored_replay_selections'].items() if count)]
], 'Actions actually stored in the final replay buffers; limited to their most recent 10 or 50 transitions')
p('All ten transitions in the final n = 10 buffer selected FIRE. All fifty transitions in the n = 50 buffer selected FACE_ENEMY, with no FIRE selections. Unlike the hypothetical grid, these are recorded selections on encountered training observations. They cover only the final buffer contents and do not give action frequencies for the full experiment. A selected FIRE action also does not prove a bullet was emitted: target freshness, gun alignment and energy conditions can block the request, and the engine controls whether a shot can occur.')
p('The executor resets target speed, turn rate and firing each tick before applying the selected action. FACE_ENEMY only turns the body towards the last known fresh target and does not request a shot. When bearing is zero, its commanded turn is zero too. Consequently, repeatedly selecting FACE_ENEMY can leave CapPeeler stationary and not shooting even while the independently controlled gun tracks Tracker. This directly connects the n = 50 stored action choices with the observed failure to shoot; it is not simply a firing-alignment restriction on an otherwise selected FIRE action.')
pagebreak()
heading('Question 6(b) — Effect of the discount factor',2)
p('I compare γ = 0, 0.5 and 0.95. A discount of zero learns immediate decision-interval rewards only. A larger discount gives future rewards more influence, which could help credit movement or aiming choices that lead to later damage or a win. I expected a positive discount to help those delayed effects. However, the intermediate hit and collision rewards already provide frequent feedback, so win rate need not increase monotonically with γ.')
p('In the first comparison, the γ = 0 and γ = 0.5 experiments both start from the same pretrained checkpoint originally fitted to the γ = 0.95 LUT. Their experiment manifests record matching starting-file hashes. The remaining settings match the baseline: architecture [5, 64, 64, 6], η = 0.001, momentum 0, initial ε = 0.25, the same 7,000-round decay and greedy-window schedule, and 20,000 recorded training rounds.')
image(gamma_fig,'CapPeeler versus Tracker: discount-factor training comparison from pretrained weights')
table(['γ','Training win rate','Last 1,000 wins','Last 1,000 mean reward','Frozen evaluation wins'],[[f'{g:g}',f'{stats(r["train"])["win"]:.2f}%',f'{stats(r["train"][-1000:])["win"]:.2f}%',f'{stats(r["train"][-1000:])["reward"]:.2f}',f'{stats(r["eval"])["win"]:.2f}%' if 'eval' in r else 'Pending'] for g,r in sorted(pre.items())],'Discount-factor results with pretrained initialization')
p('The γ = 0 run performs poorly initially, then improves abruptly around recorded round 8,100 and finishes near 98% wins. Exploration had already ended before that improvement, so the end of exploration is not the complete explanation. The γ = 0.5 run briefly performs well, then collapses and ends with no wins in its final 1,000 rounds. These changes are consistent with sensitivity to changing neural predictions and the greedy policy, but the saved metrics do not identify a unique cause. All inspected checkpoint weights are finite.')
p('The γ = 0 history contains 20,000 CSV rows but its checkpoint records 20,001 episodes. Around the restart after episode 7,328, episode 7,329 is absent from the CSV. The draft statistics use the recorded rows and do not invent the missing outcome. Opponent and battle-rule metadata are not embedded in these logs; the author confirmed that the same opponent and battle settings were used across experiments.')
heading('Random-initialization comparison',3)
p('The pretrained Q-values favour the return definition used to train the original LUT. To examine this dependence, I started a second group from random weights, using seed 42. All three initial-weight hashes match. Each γ has a separate checkpoint, and the other training settings remain the same. Matching an initialization seed does not make the complete battle trajectories identical, because the policies and encountered observations differ.')
image(random_fig,'CapPeeler versus Tracker: completed random-initialization training runs for seed 42')
complete={g:r for g,r in random.items() if len(r.get('train',[]))>=20000}
table(['γ','Training rounds','Training wins','Frozen evaluation rounds','Frozen evaluation wins'],[[f'{g:g}',f'{len(r["train"]):,}',f'{stats(r["train"])["win"]:.2f}%',f'{len(r["eval"]):,}' if 'eval' in r else 'Pending',(f'{stats(r["eval"])["win"]:.3f}%'+(' (interim)' if len(r['eval'])<20000 else '')) if 'eval' in r else 'Pending'] for g,r in sorted(complete.items())],'Random-initialization results against Tracker (seed 42; interim evaluations marked)')
p('The random γ = 0 model has only 0.24% wins in its frozen evaluation, whereas random γ = 0.5 achieves 97.76%. This reverses the corresponding pretrained training outcomes and shows why a single run should not be treated as a general ranking of discount factors. The results measure a particular initialization, opponent and training budget. Additional seeds would help assess repeatability.')
if random_eval_fig is not None:
    image(random_eval_fig,'CapPeeler versus Tracker: completed frozen evaluations after training from identical random weights')
if .95 in evaluated_random and .5 in evaluated_random:
    high=stats(evaluated_random[.95]['eval']);mid=stats(evaluated_random[.5]['eval'])
    p(f'The completed random γ = 0.95 evaluation records {high["wins"]:,} wins in {high["n"]:,} rounds ({high["win"]:.3f}%), compared with {mid["wins"]:,} wins ({mid["win"]:.3f}%) for γ = 0.5. Mean rewards are {high["reward"]:.2f} and {mid["reward"]:.2f}. The difference is only {high["wins"]-mid["wins"]} wins, or {high["win"]-mid["win"]:.3f} percentage points; this pair of evaluations does not demonstrate a meaningful final-performance advantage for either discount factor.')
    p(f'Across the 20,000-round training budget, γ = 0.95 achieved {stats(random[.95]["train"])["win"]:.2f}% wins, compared with {stats(random[.5]["train"])["win"]:.2f}% for γ = 0.5. This supports stronger performance during training for γ = 0.95 in this seed, even though the final frozen policies perform similarly. In this random-initialization comparison, the positive discounts both outperformed γ = 0. This is consistent with some benefit from future-reward credit, but one matched initialization seed is not enough to establish a universal ranking.')
p('The stationary shooting behaviour also helps interpret the discount-factor results. A firing choice can lead to damage or a win later, so future rewards can matter even when the robot does not move. A high win rate with a positive discount factor therefore does not show that the network learned a complicated movement sequence. I did not record behaviour separately for every gamma setting, so I do not assume that all those policies behave the same way.')
note('All three random-initialization discount settings have completed frozen evaluations. The supplementary pretrained gamma = 0 and 0.5 runs have training results only; their frozen evaluations remain unmeasured and are not required for the completed random-initialization comparison. Training and frozen evaluation win rates measure different conditions.')
pagebreak()
heading('Question 6(c) — Experience replay',2)
p('I implemented a bounded replay buffer containing the last n transitions (state, action, reward, next state, terminal flag). Each new transition is appended and the oldest is discarded if the buffer is full. The agent performs one backpropagation on every buffered transition in shuffled order, recomputing each TD target with the current weights. During warm-up there are fewer than n updates. Terminal transitions use reward alone and retain their terminal flag across round boundaries. With n = 1, only the newest transition is trained once, reproducing the original update without an additional update outside the replay loop.')
p('The comparison uses n = 1, 10 and 50, architecture [5, 64, 64, 6], gamma = 0.95, learning rate 0.001, momentum 0, and the same LUT-pretrained starting model. Each run uses 20,000 training rounds followed by 20,000 greedy evaluation rounds against Tracker with learning disabled. Training starts with epsilon = 0.25 and uses the same decay-to-zero at round 7,000 and ten-round greedy windows every 200 rounds. The n = 1 reference is the original completed no-replay experiment from Question 6(a), using its paired training and evaluation files. It is distinct from the additional replay1 rerun, whose training win rate was 88.005% and which has no saved frozen evaluation here; the two histories are not spliced together.')
p('Experience replay lets the agent learn more than once from an interaction it has already recorded. It may therefore learn useful behaviour with fewer new interactions with the environment. This is called sample efficiency. Randomly choosing past examples can also reduce the effect of training on a sequence of very similar observations and help make learning more stable [4]. These benefits are not guaranteed, and replay requires more weight updates, so it need not run faster. My implementation follows the assignment: it reuses every transition in the small recent buffer in a shuffled order, rather than choosing a small batch from a much larger memory.')
p('The n = 10 and n = 50 experiments use the NumPy backend. The buffer and its independent shuffle random generator are saved with the weights for resuming. Larger n changes both the retained history and the number of sequential gradient updates per decision; these effects are not isolated by this experiment. No separate target network is implemented, as permitted by the assignment.')
image(replay_training_fig, 'CapPeeler versus Tracker: online training with n = 1, 10 and 50; 200-round rolling win rate and mean reward, including exploration')
table(['Replay n','Training wins','Training mean reward','Last 1,000 wins','Last 1,000 mean reward'],
      [[str(n), f'{stats(run["train"])["win"]:.3f}%', f'{stats(run["train"])["reward"]:.2f}',
        f'{stats(run["train"][-1000:])["win"]:.1f}%', f'{stats(run["train"][-1000:])["reward"]:.2f}']
       for n, run in replay.items()], 'Experience replay training results: 20,000 rounds per setting')
image(replay_evaluation_fig, 'CapPeeler versus Tracker: separate frozen evaluations of the final replay policies, with epsilon = 0 and learning disabled; 20,000 rounds each')
table(['Replay n','Evaluation wins / rounds','Evaluation win rate','Evaluation mean reward'],
      [[str(n), f'{stats(run["eval"])["wins"]:,} / {len(run["eval"]):,}',
        f'{stats(run["eval"])["win"]:.2f}%', f'{stats(run["eval"])["reward"]:.2f}']
       for n, run in replay.items()], 'Frozen evaluation after replay training')
p('The n = 10 run wins 48.675% of training rounds, compared with 86.645% for the original single-update baseline. Its final 1,000 training rounds achieve 53.6% wins even though exploration has ended. The curve shows long periods of collapse and recovery, including a recovery near the end of training. Its final-1,000-round average mixes the late recovery with preceding failures and therefore does not describe the final checkpoint alone. Its frozen evaluation achieves 97.76% wins and mean reward 140.60, close to the baseline at 97.82% and 140.85. The 0.06 percentage-point difference is only 12 wins in 20,000 evaluations and does not demonstrate a meaningful final-policy advantage. The training/evaluation gap is consistent with sensitivity to ongoing updates, but these logs alone do not establish its cause.')
p('The n = 50 run deteriorates: win rates in successive 5,000-round training blocks are 42.76%, 24.76%, 0% and 0%. Overall training wins are 16.88%, with mean reward -120.05. Its frozen policy loses all 20,000 evaluation rounds and has mean reward -170.00. All inspected saved weight arrays are finite; the failure is not explained by NaN or infinite weights. The author observed that this policy stopped shooting. The saved-policy audit identifies FACE_ENEMY as the greedy action at all 2,700 sampled states, and the final 50 stored transitions all selected FACE_ENEMY. This action does not request firing, so its dominance explains the observed absence of shots without requiring a bullet-emission bug. It identifies the final policy failure, but does not establish why replay training led to these relative Q-values.')
example=models['Replay n=50']['stored_replay_examples'][0]
p('For a concrete observation in the final n = 50 replay buffer, the target is approximately 139 units away at bearing 0 degrees, with own energy 84 and Tracker energy 106. The actual stored selection is FACE_ENEMY. Re-evaluating that observation with the final saved weights gives the following estimates. The final weights need not be identical to the weights at the instant the transition was first collected.')
table(['Action','Final n = 50 Q-value'],[[name.replace('_',' ').title(),f'{value:.2f}'] for name,value in example['current_q'].items()], 'Final-network action values at one observation actually stored in the n = 50 buffer')
p('FACE_ENEMY has the largest estimate, approximately -68.66, while FIRE is approximately -96.58. Greedy selection therefore favours FACE_ENEMY even though both values are negative. This explains the selected action; it does not mean the predicted returns are accurate or that facing the enemy is a successful strategy. The contrast with the firing-dominated baseline shows that similar network architectures can end in very different action preferences after online updates.')
p('With these settings, larger replay buffers did not improve the measured outcome. Holding the per-update learning rate at 0.001 while performing up to 50 updates per new transition increases the amount of optimization between decisions. Repeated updates to related recent examples, shared-weight interference and changing bootstrap targets are possible contributors to instability, rather than demonstrated causes. Replay size also changes computation time, which was not logged during these battles. Lower learning rates or a separate target network would be reasonable future experiments, but are not required to report these completed results. One run per setting is insufficient to claim replay is generally harmful.')
heading('Why replay might help and why Tracker may limit the benefit',3)
p('Tracker moving directly towards CapPeeler may help explain why n = 10 gave almost the same final result as no replay. Both saved policies mostly choose FIRE, and stationary shooting already wins most rounds. Reusing more examples may add little useful information if many examples describe the same simple situation. The final win rates of 97.82% and 97.76% fit this explanation, but do not prove it. It also does not explain the n = 50 failure by itself: that policy stopped choosing FIRE. Repeated updates and changing Q-value estimates may have contributed to that failure, as discussed above.')
p('Replay did not give the improvement in learning stability or learning from fewer interactions that I had hoped for. Every setting was trained for 20,000 rounds, but rounds can have different lengths and numbers of decisions. A final win rate alone therefore does not show how many interactions a method needed to learn. A better comparison would count decisions or game ticks and measure how many were needed to reach the same sustained win rate, repeating the experiment to check that the result is consistent.')
p('A useful next experiment would be to train against a different opponent, such as Strafer, or against several opponents. If the opponent moves differently, CapPeeler may need a different balance of moving and shooting. That could give replay more useful examples to learn from. This is an idea for future testing, not a result: I have not tested Strafer, and replay is not guaranteed to help against it.')
p('Replay reuses earlier transitions and randomizes update order. A separate target network changes the source of the bootstrap value: its weights remain fixed between periodic copies from the online network. This reduces the immediate feedback between changing predictions and targets [1]. The assignment does not require implementing this second network. In a γ = 0 experiment, the bootstrap term vanishes, so a target network would not affect the target.')
equation('y = r + γ maxa′ Q̂(s′, a′; w⁻),     w⁻ ← w periodically')
heading('Draft completion checklist',2)
p('Before submission: review the report text and figures; update the table of contents and table of figures in Word; export the final PDF and inspect pagination and code readability. The required random-initialization gamma evaluations and replay comparisons are complete. Supplementary frozen evaluations of pretrained gamma = 0 and 0.5, multiple random seeds and additional replay tuning are optional extensions, not prerequisites for the reported comparisons. The implementation appendix has been refreshed to include replay code and tests. Qualitative behaviour observations and the saved-policy action audit are included, covering stationary firing in the winning policy and the absence of shooting in n = 50. Full battle action traces, firing-event counts and trajectories were not recorded; these would strengthen the comparison, but are not claimed as measured data.')
heading('References',1)
p('[1] V. Mnih et al., “Human-level control through deep reinforcement learning,” Nature, vol. 518, pp. 529–533, 2015. DOI: 10.1038/nature14236. https://doi.org/10.1038/nature14236. Used for the instability, replay and separate-target-network discussion.')
p('[2] CPEN 502, Part 3 — Reinforcement Learning with Backpropagation: assignment instructions and Questions 5–6, supplied with this project.')
p('[3] Saved project artifacts: training/qlearning/cappeeler.npz; training/qlearning-nn-bipolarsigmoid/; and doc/Part 3/comparisons/. Exact CSV inputs, file hashes and computed statistics for this draft are recorded in report_figures/result_audit.json. The action audit is recorded in action_audit/policy_action_audit.json and policy_action_shares.csv, generated by test/audit_saved_policy_actions.py; it preserves the input checkpoint files.')
p('[4] V. Mnih et al., "Playing Atari with Deep Reinforcement Learning," arXiv:1312.5602, 2013, Section 4. https://arxiv.org/abs/1312.5602. Used for replay data reuse, randomized sampling and learning-stability motivation.')
pagebreak();heading('Appendix — Current implementation')
p('The following are actual Python source listings, using a shared Code Listing style at 8 pt to limit page count. Plotting and draft-generation scripts are excluded. The LUTInterface file is included because it contains the State, Action and EpsilonSchedule definitions used by the neural agent. BaseInterface is included in full. Replay code and its tests are included. Configuration listings show the current file settings at report generation time; saved checkpoint metadata and the results tables identify the actual experimental settings.')
code_files=['src/bots/CapPeeler/CapPeeler.py','src/NNAgent.py','src/CuPyReplay.py','src/NNInterface.py','src/BaseInterface.py',
            'src/LUTInterface.py','src/main.py','src/gamma_experiment.py','src/robocode.py','src/BotDiagnostics.py',
            'test/audit_saved_policy_actions.py','test/test_experience_replay.py','test/test_nn_agent.py','test/test_nn_activations.py','test/test_nn_lut_training.py','test/test_gamma_experiment.py']
for name in code_files:
    path=ROOT/name
    if not path.exists():continue
    heading(name,2)
    text=path.read_text(encoding='utf-8-sig')
    for line in text.splitlines():paragraph(line, 'CodeListing')
    blocks.append('<pre>'+html.escape(text)+'</pre>')

body.append(sect)
package['word/document.xml']=E.tostring(doc,encoding='utf-8',xml_declaration=True)
package['word/_rels/document.xml.rels']=E.tostring(rels,encoding='utf-8',xml_declaration=True)
style='''<w:style w:type="paragraph" w:styleId="CodeListing"><w:name w:val="Code Listing"/><w:basedOn w:val="Normal"/><w:pPr><w:spacing w:before="0" w:after="0" w:line="174" w:lineRule="exact"/><w:widowControl w:val="0"/></w:pPr><w:rPr><w:rFonts w:ascii="Consolas" w:hAnsi="Consolas"/><w:sz w:val="16"/></w:rPr></w:style>'''
styles=package['word/styles.xml'].decode('utf-8')
if 'w:styleId="CodeListing"' not in styles:styles=styles.replace('</w:styles>',style+'</w:styles>')
package['word/styles.xml']=styles.encode('utf-8')
for name in list(package):
    if name.startswith('word/header') and name.endswith('.xml'):
        is_first=name in ['word/header2.xml','word/header4.xml']
        package[name]=(f'<w:hdr xmlns:w="{W}"><w:p><w:r><w:t>'+('' if is_first else 'Assignment #3 — CPEN 502')+'</w:t></w:r></w:p></w:hdr>').encode('utf-8')
settings=package.get('word/settings.xml',b'').decode('utf-8')
if '</w:settings>' in settings:
    settings=settings.replace('</w:settings>','<w:updateFields w:val="true"/></w:settings>')
    package['word/settings.xml']=settings.encode('utf-8')
package.update(images)
temporary=REPORT.with_suffix('.docx.tmp')
with ZipFile(temporary,'w',ZIP_DEFLATED) as z:
    for name,data in package.items():z.writestr(name,data)
temporary.replace(REPORT)

css='''@page{size:Letter;margin:.8in .7in .7in .9in}body{font:12pt "Times New Roman",serif;color:#111}h1,h2,h3{font-family:Arial,sans-serif;break-after:avoid}h1{font-size:16pt}h2{font-size:14pt}h3{font-size:12pt}p{margin:6pt 0;line-height:1.15}img{display:block;width:100%;height:auto;max-height:8.1in;object-fit:contain;break-inside:avoid}table{width:100%;border-collapse:collapse;font-size:10pt;margin:8pt 0}td,th{border:1px solid #888;padding:5pt;vertical-align:top}th{background:#e8eef4}tr{break-inside:avoid}thead{display:table-header-group}.caption{font:10pt Arial,sans-serif;margin:6pt 0 10pt;break-before:avoid}.equation{text-align:center;font:12pt "Cambria Math",serif}.pagebreak{break-before:page}.cover{height:8in;display:flex;flex-direction:column;justify-content:center;text-align:center}.cover h1,.cover h2{border:0}.pending{border-left:3px solid #a75a13;padding-left:9pt;background:#fff7ed}pre{font:8pt/8.7pt Consolas,monospace;white-space:pre-wrap;overflow-wrap:anywhere;margin:4pt 0}'''
preview=HERE/'Part3_draft_preview.html'
preview.write_text('<!doctype html><html><head><meta charset="utf-8"><title>CPEN 502 Part 3 draft</title><style>'+css+'</style></head><body>'+''.join(blocks)+'</body></html>',encoding='utf-8')
(FIGS/'result_audit.json').write_text(json.dumps(dict(rmse=rmse,half_sse=half_sse,states=len(samples),targets=len(errors),results=audit),indent=2),encoding='utf-8')
with ZipFile(REPORT) as z:
    assert z.testzip() is None
    E.fromstring(z.read('word/document.xml'))
print('DOCX:',REPORT)
print('PREVIEW:',preview)
print('FIGURES:',figure_count,'TABLES:',table_count,'RMSE:',rmse)
