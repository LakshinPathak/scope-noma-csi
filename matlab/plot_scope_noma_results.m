%% SCOPE-NOMA publication figures: separate title-free panels with legends
% MATLAB R2021b or newer.
% Reads the exact CSV files under results/ and exports seven independent
% figures as 600 dpi PNG and vector PDF. No figure contains an in-plot title.

clear; close all; clc;
rootDir = fileparts(fileparts(mfilename('fullpath')));
resultDir = fullfile(rootDir,'results');
figureDir = fullfile(rootDir,'figures_matlab_separate');
if ~exist(figureDir,'dir'), mkdir(figureDir); end

powerT = readtable(fullfile(resultDir,'sweep_power.csv'));
energyT = readtable(fullfile(resultDir,'sweep_energy.csv'));
sicT = readtable(fullfile(resultDir,'sweep_sic.csv'));
shockT = readtable(fullfile(resultDir,'plot_shock.csv'));
mobT = readtable(fullfile(resultDir,'plot_mobility.csv'));
latT = readtable(fullfile(resultDir,'plot_latency.csv'));
scaT = readtable(fullfile(resultDir,'sca_convergence.csv'));

methods = {'SCOPE-NOMA','Direct-SLM','Attn-SIC','Fitted-Q', ...
    'CDP-SCA','Random-SCA','OMA-SWIPT','Exhaustive-SCA'};
markers = {'o','s','^','v','d','p','x','*'};
styles = {'-','--','-.',':','--','-.',':','-'};
C = lines(numel(methods));

fig = newFigure(); ax = axes(fig);
plotMetric(ax,powerT,'total_power','sum_rate',methods,markers,styles,C,false);
xlabel(ax,'Total normalized transmit power'); ylabel(ax,'Sum rate (bit/s/Hz)');
legend(ax,'Location','best','NumColumns',2,'FontSize',8); savePanel(fig,figureDir,'Figure_result_1');

fig = newFigure(); ax = axes(fig);
plotMetric(ax,energyT,'energy_scale','sum_rate',methods,markers,styles,C,false);
xlabel(ax,'Energy-demand scaling factor'); ylabel(ax,'Sum rate (bit/s/Hz)');
legend(ax,'Location','best','NumColumns',2,'FontSize',8); savePanel(fig,figureDir,'Figure_result_2');

fig = newFigure(); ax = axes(fig);
plotMetric(ax,sicT,'residual_sic','outage',methods,markers,styles,C,true);
xlabel(ax,'Residual SIC factor'); ylabel(ax,'Outage probability (%)');
legend(ax,'Location','best','NumColumns',2,'FontSize',8); savePanel(fig,figureDir,'Figure_result_3');

fig = newFigure(); ax = axes(fig);
plotMetric(ax,shockT,'shock_probability','utility',methods,markers,styles,C,false);
xlabel(ax,'Channel-shock probability'); ylabel(ax,'Reconfiguration-aware utility');
legend(ax,'Location','best','NumColumns',2,'FontSize',8); savePanel(fig,figureDir,'Figure_result_4');

fig = newFigure(); ax = axes(fig); hold(ax,'on');
plotSelected(ax,mobT,'SCOPE-NOMA','invocation_rate','o','-',C(1,:),'SCOPE invocation');
plotSelected(ax,mobT,'SCOPE-NOMA','reconfiguration_rate','s','--',C(2,:),'SCOPE graph change');
plotSelected(ax,mobT,'Direct-SLM','reconfiguration_rate','^','-.',C(3,:),'Direct-SLM graph change');
plotSelected(ax,mobT,'Attn-SIC','reconfiguration_rate','d',':',C(4,:),'Attn-SIC graph change');
plotSelected(ax,mobT,'Fitted-Q','reconfiguration_rate','p','--',C(5,:),'Fitted-Q graph change');
xlabel(ax,'Channel AR coefficient'); ylabel(ax,'Slot fraction (%)'); grid(ax,'on'); box(ax,'on');
legend(ax,'Location','best','NumColumns',2,'FontSize',8); savePanel(fig,figureDir,'Figure_result_5');

fig = newFigure(); ax = axes(fig);
[~,idx] = ismember(methods,latT.method);
Y = [latT.median_latency_ms(idx),latT.p95_latency_ms(idx)];
bar(ax,Y,'grouped');
set(ax,'XTick',1:numel(methods), ...
    'XTickLabel',{'SCOPE','Direct','Attn','Fitted-Q','CDP','Random','OMA','Exhaustive'});
xtickangle(ax,25); ylabel(ax,'All-slot planner latency (ms)'); grid(ax,'on'); box(ax,'on');
legend(ax,{'Median','95th percentile'},'Location','northwest','FontSize',8);
savePanel(fig,figureDir,'Figure_result_6');

fig = figure('Color','w','Position',[100 100 700 520]); ax = axes(fig); hold(ax,'on');
plot(ax,scaT.iteration,100*scaT.mean_relative_gap,'-o','LineWidth',2.3,'MarkerSize',6, ...
    'DisplayName','Mean relative gap');
plot(ax,scaT.iteration,100*scaT.p95_relative_gap,'--s','LineWidth',2.0,'MarkerSize',5.5, ...
    'DisplayName','95th-percentile gap');
xlabel(ax,'SCA iteration'); ylabel(ax,'Relative objective gap (%)');
xticks(ax,1:2:max(scaT.iteration)); grid(ax,'on'); box(ax,'on');
legend(ax,'Location','northeast','FontSize',8); savePanel(fig,figureDir,'Figure_result_7');

function fig = newFigure()
    fig = figure('Color','w','Position',[100 100 760 560]);
end
function savePanel(fig,figureDir,name)
    allAxes = findall(fig,'Type','axes');
    set(allAxes,'FontName','Times New Roman','FontSize',13,'LineWidth',1.1);
    exportgraphics(fig,fullfile(figureDir,[name '.png']),'Resolution',600);
    exportgraphics(fig,fullfile(figureDir,[name '.pdf']),'ContentType','vector');
    close(fig);
end
function plotMetric(ax,T,xName,yName,methods,markers,styles,C,asPercent)
    hold(ax,'on');
    for i = 1:numel(methods)
        q = strcmp(T.method,methods{i}); x = T.(xName)(q); y = T.(yName)(q);
        [x,ord] = sort(x); y = y(ord); if asPercent, y = 100*y; end
        lw = 1.7; ms = 7;
        if strcmp(methods{i},'SCOPE-NOMA') || strcmp(methods{i},'Exhaustive-SCA'), lw = 2.5; ms = 8; end
        plot(ax,x,y,'LineStyle',styles{i},'Marker',markers{i},'Color',C(i,:), ...
            'LineWidth',lw,'MarkerSize',ms,'DisplayName',methods{i});
    end
    grid(ax,'on'); box(ax,'on');
end
function plotSelected(ax,T,method,metric,marker,style,color,label)
    q = strcmp(T.method,method); [x,ord] = sort(T.ar_coefficient(q));
    y = 100*T.(metric)(q); y = y(ord);
    plot(ax,x,y,'Marker',marker,'LineStyle',style,'Color',color, ...
        'LineWidth',2.2,'MarkerSize',7,'DisplayName',label);
end
