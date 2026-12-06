from matplotlib import pyplot as plt

BLUE,GREEN,ORANGE,GRAY,PURPLE='#1559A6','#26704A','#CF7C24','#707A83','#806197'
LEADS=[1,3,6,12,24,48,72,120,168,240,360,540,720,4320]
ARCHES=[('lstm','LSTM'),('gru','GRU'),('bilstm','BiLSTM'),('tcn','TCN'),('convlstm','ConvLSTM'),('patchtst','PatchTST'),('itrans','iTransformer'),('dlinear','DLinear'),('autoformer','Autoformer'),('timesnet','TimesNet')]


def theme():
    # Matplotlib uses its local serif fallback on systems without Times New Roman.
    plt.rcParams.update({
        'font.family':'serif','font.serif':['Times New Roman','DejaVu Serif'],'font.size':14,
        'axes.titlesize':16,'axes.titleweight':'bold','axes.titlelocation':'left',
        'axes.labelsize':14,'xtick.labelsize':12.5,'ytick.labelsize':12.5,
        'legend.fontsize':12.5,'axes.linewidth':.9,'axes.edgecolor':'#222222',
        'xtick.direction':'in','ytick.direction':'in','axes.unicode_minus':True,
        'axes.spines.top':True,'axes.spines.right':True,
        'lines.linewidth':2,'pdf.fonttype':42,'ps.fonttype':42,'svg.fonttype':'none',
        'savefig.facecolor':'white','figure.facecolor':'white',
        'mathtext.fontset':'custom','mathtext.rm':'Times New Roman',
        'mathtext.it':'Times New Roman:italic','mathtext.bf':'Times New Roman:bold',
    })


def style(ax,title,grid='y'):
    ax.set_title(title,pad=11)
    ax.grid(axis=grid,color='#D2D7DC',linewidth=.7,alpha=.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=4,width=.8)


def lead_labels(values,unit=True):
    return ['180 d' if v==4320 else f'{v} h' if unit else str(v) for v in values]
