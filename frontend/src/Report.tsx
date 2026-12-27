import { useUI } from './Locale';
type Evaluation = Record<string, unknown>;

export default function Report({ evaluations }: { evaluations: Evaluation[] }) {
  const t = useUI();
  const evaluation = evaluations[0];
  const score = evaluation?.score_10 ?? evaluation?.current_score_10;
  const wer = evaluation?.current_estimated_wer;
  const exact = evaluation?.exact_metrics as { current?: { wer: number; cer: number } } | undefined;
  return <div>
    {evaluation && <div className="evaluation-summary">
      <div className="evaluation-metrics">
        {typeof score === 'number' && <div><span>{t("Độ trung thành · ước lượng")}</span><strong>{score.toFixed(1)}<small> / 10</small></strong></div>}
        {typeof wer === 'number' && <div><span>{t("WER · model ước lượng")}</span><strong>{(wer * 100).toFixed(1)}<small>%</small></strong></div>}
        {typeof evaluation.adequacy_10 === 'number' && <div><span>{t("Đúng nghĩa · ước lượng")}</span><strong>{evaluation.adequacy_10.toFixed(1)}<small> / 10</small></strong></div>}
        {typeof evaluation.completeness_10 === 'number' && <div><span>{t("Đầy đủ · ước lượng")}</span><strong>{evaluation.completeness_10.toFixed(1)}<small> / 10</small></strong></div>}
        {exact?.current && <><div><span>{t("WER · so với bản chuẩn")}</span><strong>{(exact.current.wer * 100).toFixed(1)}<small>%</small></strong></div><div><span>{t("CER · so với bản chuẩn")}</span><strong>{(exact.current.cer * 100).toFixed(1)}<small>%</small></strong></div></>}
      </div>
      {typeof evaluation.rationale === 'string' && <p>{evaluation.rationale}</p>}
      {Array.isArray(evaluation.issues) && evaluation.issues.length > 0 && <ul>{evaluation.issues.map((issue, i) => <li key={i}>{String(issue)}</li>)}</ul>}
      <p className="metric-note">{t("Điểm từ model là ước lượng. WER/CER chính xác chỉ có khi đối chiếu với bản chuẩn.")}</p>
    </div>}
    {!evaluation && <div className="output-empty"><h3>{t("Báo cáo không có điểm đánh giá.")}</h3><p>{t("Mở tab JSON để xem dữ liệu pipeline trả về.")}</p></div>}
  </div>;
}
