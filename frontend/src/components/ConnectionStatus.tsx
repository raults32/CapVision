export type Connection = "checking" | "online" | "offline";

interface Props {
  connection: Connection;
  modelReady: boolean | null;
  latencyMs: number | null;
}

export function ConnectionStatus({ connection, modelReady, latencyMs }: Props) {
  let text: string;
  let tone: string;
  if (connection === "checking") {
    text = "Conectando…";
    tone = "info";
  } else if (connection === "offline") {
    text = "Sin conexión con la PC";
    tone = "error";
  } else if (modelReady) {
    text = latencyMs !== null ? `Conectado · ${latencyMs.toFixed(0)} ms` : "Conectado · modelo listo";
    tone = "good";
  } else {
    text = "Conectado · sin modelo";
    tone = "warn";
  }
  return (
    <div className={`conn conn--${tone}`} role="status" data-testid="connection">
      <span className="conn__dot" aria-hidden="true" />
      {text}
    </div>
  );
}
