namespace {
// pairdump <fens_in> <bin_out>: for each FEN write float32 x6:
// valid, symmetric white-POV eval without grain (tempo cancels), phase(0..128), scale factor(0..64), rule50, white-POV eval of P
void pairdump(const std::string& inF, const std::string& outF) {
  std::ifstream in(inF);
  std::ofstream out(outF, std::ios::binary);
  Eval::DumpMode = true;
  auto evalw = [&](const std::string& f, bool& ok, int& ph, int& sf, int& r50) -> double {
      StateInfo s;
      Position q;
      q.set(f, false, &s, Threads.main());
      if (q.checkers()) { ok = false; return 0; }
      Eval::DumpPhase = -1;
      Value v = Eval::evaluate(q);
      if (Eval::DumpPhase < 0) { ok = false; return 0; }
      ph = Eval::DumpPhase; sf = Eval::DumpSF; r50 = q.rule50_count();
      return q.side_to_move() == WHITE ? double(v) : -double(v);
  };
  std::string fen;
  size_t n = 0;
  while (std::getline(in, fen))
  {
      if (fen.empty()) continue;
      float row[6] = {0, 0, 0, 0, 0, 0};
      bool ok = true;
      int ph = 0, sf = 0, r50 = 0, ph2 = 0, sf2 = 0, r502 = 0;
      double v1 = evalw(fen, ok, ph, sf, r50), v2 = 0;
      if (ok)
      {
          std::istringstream ss(fen);
          std::string b, c, cr, ep, h, fm;
          ss >> b >> c >> cr >> ep >> h >> fm;
          std::string f2 = b + " " + (c == "w" ? "b" : "w") + " " + cr + " - " + (h.empty() ? "0" : h) + " " + (fm.empty() ? "1" : fm);
          v2 = evalw(f2, ok, ph2, sf2, r502);
      }
      if (ok)
      {
          row[0] = 1; row[1] = float(0.5 * (v1 + v2)); row[2] = float(ph); row[3] = float(sf); row[4] = float(r50); row[5] = float(v1);
      }
      out.write(reinterpret_cast<const char*>(row), sizeof(row));
      ++n;
  }
  Eval::DumpMode = false;
  sync_cout << "pairdump " << n << " positions" << sync_endl;
}
} // namespace
