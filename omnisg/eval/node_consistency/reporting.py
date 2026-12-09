"""Independent JSON/CSV/portable HTML reports; scores are not probabilities."""
import csv
import html
import json
import shutil
from pathlib import Path
from .io import write_json,digest


def write_csv(path,rows,fields=None):
    fields=fields or list(rows[0]) if rows else fields or []
    with Path(path).open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader()
        for row in rows:
            writer.writerow({k:json.dumps(v,ensure_ascii=False) if isinstance(v,(list,dict)) else v for k,v in row.items() if k in fields})


def html_report(path,rows,summary):
    esc=html.escape
    cards=[]
    for row in sorted(rows,key=lambda r:(r.get('aggregated_similarity') is None,r.get('aggregated_similarity') or 0)):
        score=row.get('aggregated_similarity');views=[]
        for view in row['per_view_similarity']:
            relative=Path(view['image_path']).relative_to(Path(path).parent)
            views.append(f'<figure><img loading="lazy" src="{esc(relative.as_posix(),quote=True)}"><figcaption>{esc(str(view["view_id"]))}: cosine {view["cosine_similarity"]:.6f}</figcaption></figure>')
        status=row['evaluation_status']
        cards.append(f'<article data-score="{score if score is not None else 2}" data-status="{esc(status)}"><h2>{esc(row["scene_id"])} / {esc(row["node_id"])} — {esc(row["predicted_label"])}</h2><p>{esc(status)} | aggregate={score} | mean={row["mean_similarity"]} | max={row["max_similarity"]} | median={row["median_similarity"]}</p><div class="views">'+''.join(views)+'</div><details><summary>Source evidence / errors</summary><pre>'+esc(json.dumps({'views':row['per_view_similarity'],'rejected_views':row.get('rejected_views'),'error':row.get('error')},ensure_ascii=False,indent=2))+'</pre></details></article>')
    document='''<!doctype html><html lang="zh"><meta charset="utf-8"><title>SigLIP2 Node Consistency</title>
<style>body{font:16px sans-serif;margin:24px;background:#f4f6f8}article{background:white;padding:18px;margin:18px 0;border:1px solid #ccd}.views{display:flex;gap:12px;flex-wrap:wrap}figure{margin:0;width:280px}img{width:280px;height:280px;object-fit:contain;background:#808080}pre{white-space:pre-wrap;overflow-wrap:anywhere}button{padding:8px;margin:4px}</style>
<h1>SigLIP2 Image–Text Consistency</h1><p>Cosine similarity is not probability or GT accuracy. No external assets or services.</p>
<button onclick="sortCards(false)">低分优先</button><button onclick="sortCards(true)">高分优先</button><p id="summary">'''+esc(json.dumps(summary,ensure_ascii=False))+'''</p><main>'''+''.join(cards)+'''</main><script>
function sortCards(desc){const main=document.querySelector('main');[...main.children].sort((a,b)=>{let x=+a.dataset.score,y=+b.dataset.score;if(x===2)return 1;if(y===2)return -1;return desc?y-x:x-y}).forEach(e=>main.appendChild(e))}
</script></html>'''
    Path(path).write_text(document,encoding='utf-8')


def export_reports(output,rows,scene_rows,summary,scan,visualize=False):
    output=Path(output)
    write_json(output/'node_results.json',{'nodes':rows})
    write_json(output/'summary.json',summary)
    write_csv(output/'node_results.csv',rows,fields=['scene_id','node_id','modality','predicted_label','predicted_bbox',
        'image_paths','per_view_similarity','mean_similarity','max_similarity','median_similarity','aggregated_similarity',
        'min_similarity','std_similarity','aggregation','num_valid_views','evaluation_status','threshold_used','error'])
    write_csv(output/'scene_results.csv',scene_rows)
    write_csv(output/'threshold_scan.csv',scan,fields=['threshold_used','num_evaluated','num_consistent','num_inconsistent',
        'micro_average_consistency_rate','macro_average_consistency_rate','image_coverage'])
    lines=['# SigLIP2 节点图文一致性评测','','连续余弦相似度不是正确概率，不使用 GT 类别或关系。',
        '',f'阈值：{summary["threshold_used"]}；聚合：{summary["aggregation"]}',
        f'节点：{summary["num_predicted"]}；有效：{summary["num_evaluated"]}；缺图：{summary["num_missing_image"]}；错误：{summary["num_errors"]}',
        f'图像覆盖率：{summary["image_coverage"]}',f'Micro Consistency Rate：{summary["micro_average_consistency_rate"]}',
        f'Macro Consistency Rate：{summary["macro_average_consistency_rate"]}',
        '', '未指定阈值时，一致率为空；threshold_scan.csv只列扫描结果，不推荐或自动挑选阈值。',
        '', '## 场景统计','','| 场景 | 模态 | 预测节点 | 有效节点 | 缺图 | 图像覆盖率 | 平均相似度 |',
        '|---|---|---:|---:|---:|---:|---:|']
    for row in scene_rows:
        lines.append(f'| {row["scene_id"]} | {row["modality"]} | {row["num_predicted"]} | {row["num_evaluated"]} | {row["num_missing_image"]} | {row["image_coverage"]} | {row["mean_similarity"]} |')
    (output/'report.md').write_text('\n'.join(lines)+'\n')
    # Separate modality artifacts share exactly the node-level scored evidence.
    for name in ['manifests','scores','summaries']:(output/name).mkdir(exist_ok=True)
    write_csv(output/'summaries/overall_summary.csv',[{'modality':m,**stats} for m,stats in summary['by_modality'].items()]+[{'modality':'overall',**{k:v for k,v in summary.items() if not isinstance(v,(list,dict))}}])
    for modality,display in [('image','image'),('video','video'),('pointcloud','3d')]:
        selected=[r for r in rows if r['modality']==modality]
        write_json(output/'manifests'/f'{display}_nodes.json',{'nodes':[{k:r.get(k) for k in ['scene_id','node_id','prediction_path','prediction_sha256','prepared_views']} for r in selected]})
        write_csv(output/'scores'/f'{display}_scores.csv',selected)
        write_json(output/'summaries'/f'{display}_summary.json',summary['by_modality'].get(modality,{}))
    from .figures import generate_figures
    write_csv(output/'threshold_scan_by_modality.csv',generate_figures(output,rows,scene_rows))
    if visualize:html_report(output/'report.html',rows,summary)
