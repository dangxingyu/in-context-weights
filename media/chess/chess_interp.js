/**
 * Float64 sparse outer-interpreter and standard chess rules in plain JavaScript.
 *
 * Dual-mode publishable module:
 *   - In the main browser window (or Node.js), exposes `ChessInterpAPI` containing:
 *       * `ChessBoard`: standard chess rules and SAN/PGN codec (drives the displayed board
 *         purely from PGN text; never passed as an input to the transformer).
 *       * `OuterChessInterpreter`: IEEE 754 float64 sparse execution of the outer GPT-2
 *         interpreter (order-3 6-head Richardson softmax attention over normalized 8-bit
 *         prompt weight rows + zero-sum anchor, float64 LayerNorm, causal inner attention
 *         with KV cache, tanh-GELU).
 *       * `ChessInterpEngine`: async client that runs model loading and inference inside a
 *         Web Worker (using this same file as `workerUrl`) so slow devices never block UI.
 *   - Inside a Web Worker, registers `self.onmessage` automatically to load LILC-v1 `.bin.gz`
 *     weight prompts and execute unfiltered greedy decoding + exact best-first legal-move
 *     character-product scoring.
 *
 * Zero external dependencies.
 */
(function (root) {
  'use strict';

  /* ============================================================================
   * 1. Chess rules and SAN / PGN codec (for board display and legality checks)
   * ============================================================================ */

  var FILES = 'abcdefgh';
  var RANKS = '12345678';
  var KNIGHT_D = [[-2, -1], [-2, 1], [-1, -2], [-1, 2], [1, -2], [1, 2], [2, -1], [2, 1]];
  var KING_D = [[-1, -1], [-1, 0], [-1, 1], [0, -1], [0, 1], [1, -1], [1, 0], [1, 1]];
  var BISHOP_D = [[-1, -1], [-1, 1], [1, -1], [1, 1]];
  var ROOK_D = [[-1, 0], [1, 0], [0, -1], [0, 1]];
  var QUEEN_D = BISHOP_D.concat(ROOK_D);

  function sqIndex(r, f) { return r * 8 + f; }
  function sqRank(sq) { return sq >> 3; }
  function sqFile(sq) { return sq & 7; }
  function sqName(sq) { return FILES[sq & 7] + RANKS[sq >> 3]; }
  function parseSq(name) {
    var f = FILES.indexOf(name[0]);
    var r = RANKS.indexOf(name[1]);
    return (f < 0 || r < 0) ? -1 : r * 8 + f;
  }
  function pieceColor(p) { return p === '' ? '' : (p === p.toUpperCase() ? 'w' : 'b'); }

  function ChessBoard() {
    this.reset();
  }

  ChessBoard.prototype.reset = function () {
    this.loadFen('rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1');
    this.history = [];
  };

  ChessBoard.prototype.cloneState = function () {
    return {
      board: this.board.slice(),
      turn: this.turn,
      castling: this.castling,
      ep: this.ep,
      halfmove: this.halfmove,
      fullmove: this.fullmove,
    };
  };

  ChessBoard.prototype.restoreState = function (st) {
    this.board = st.board.slice();
    this.turn = st.turn;
    this.castling = st.castling;
    this.ep = st.ep;
    this.halfmove = st.halfmove;
    this.fullmove = st.fullmove;
  };

  ChessBoard.prototype.loadFen = function (fen) {
    var parts = fen.trim().split(/\s+/);
    var rows = parts[0].split('/');
    this.board = new Array(64).fill('');
    for (var ri = 0; ri < 8; ri++) {
      var r = 7 - ri;
      var f = 0;
      var row = rows[ri];
      for (var i = 0; i < row.length; i++) {
        var ch = row[i];
        if (ch >= '1' && ch <= '8') {
          f += parseInt(ch, 10);
        } else {
          this.board[sqIndex(r, f)] = ch;
          f++;
        }
      }
    }
    this.turn = parts[1] || 'w';
    this.castling = (parts[2] && parts[2] !== '-') ? parts[2] : '';
    this.ep = (parts[3] && parts[3] !== '-') ? parseSq(parts[3]) : -1;
    this.halfmove = parseInt(parts[4] || '0', 10);
    this.fullmove = parseInt(parts[5] || '1', 10);
    this.history = [];
  };

  ChessBoard.prototype.toFen = function () {
    var rows = [];
    for (var r = 7; r >= 0; r--) {
      var line = '';
      var empty = 0;
      for (var f = 0; f < 8; f++) {
        var p = this.board[sqIndex(r, f)];
        if (!p) {
          empty++;
        } else {
          if (empty) { line += empty; empty = 0; }
          line += p;
        }
      }
      if (empty) line += empty;
      rows.push(line);
    }
    return [
      rows.join('/'),
      this.turn,
      this.castling || '-',
      this.ep >= 0 ? sqName(this.ep) : '-',
      String(this.halfmove),
      String(this.fullmove),
    ].join(' ');
  };

  ChessBoard.prototype.isSquareAttacked = function (sq, byColor) {
    var r = sqRank(sq), f = sqFile(sq);
    var bd = this.board;
    var pawn = byColor === 'w' ? 'P' : 'p';
    var pr = byColor === 'w' ? r - 1 : r + 1;
    if (pr >= 0 && pr < 8) {
      if (f > 0 && bd[sqIndex(pr, f - 1)] === pawn) return true;
      if (f < 7 && bd[sqIndex(pr, f + 1)] === pawn) return true;
    }
    var knight = byColor === 'w' ? 'N' : 'n';
    for (var i = 0; i < KNIGHT_D.length; i++) {
      var nr = r + KNIGHT_D[i][0], nf = f + KNIGHT_D[i][1];
      if (nr >= 0 && nr < 8 && nf >= 0 && nf < 8 && bd[sqIndex(nr, nf)] === knight) return true;
    }
    var king = byColor === 'w' ? 'K' : 'k';
    for (var j = 0; j < KING_D.length; j++) {
      var kr = r + KING_D[j][0], kf = f + KING_D[j][1];
      if (kr >= 0 && kr < 8 && kf >= 0 && kf < 8 && bd[sqIndex(kr, kf)] === king) return true;
    }
    var bishop = byColor === 'w' ? 'B' : 'b';
    var queen = byColor === 'w' ? 'Q' : 'q';
    for (var b = 0; b < BISHOP_D.length; b++) {
      var dr = BISHOP_D[b][0], df = BISHOP_D[b][1];
      var cr = r + dr, cf = f + df;
      while (cr >= 0 && cr < 8 && cf >= 0 && cf < 8) {
        var p = bd[sqIndex(cr, cf)];
        if (p) {
          if (p === bishop || p === queen) return true;
          break;
        }
        cr += dr; cf += df;
      }
    }
    var rook = byColor === 'w' ? 'R' : 'r';
    for (var rk = 0; rk < ROOK_D.length; rk++) {
      var rdr = ROOK_D[rk][0], rdf = ROOK_D[rk][1];
      var rcr = r + rdr, rcf = f + rdf;
      while (rcr >= 0 && rcr < 8 && rcf >= 0 && rcf < 8) {
        var p2 = bd[sqIndex(rcr, rcf)];
        if (p2) {
          if (p2 === rook || p2 === queen) return true;
          break;
        }
        rcr += rdr; rcf += rdf;
      }
    }
    return false;
  };

  ChessBoard.prototype.kingSquare = function (color) {
    var k = color === 'w' ? 'K' : 'k';
    for (var sq = 0; sq < 64; sq++) {
      if (this.board[sq] === k) return sq;
    }
    return -1;
  };

  ChessBoard.prototype.inCheck = function (color) {
    var c = color || this.turn;
    var ksq = this.kingSquare(c);
    if (ksq < 0) return false;
    return this.isSquareAttacked(ksq, c === 'w' ? 'b' : 'w');
  };

  ChessBoard.prototype.applyMoveRaw = function (mv) {
    var bd = this.board;
    var p = bd[mv.from];
    var color = this.turn;
    var opp = color === 'w' ? 'b' : 'w';
    var captured = bd[mv.to];
    bd[mv.from] = '';

    if (mv.epCapture) {
      var capSq = color === 'w' ? mv.to - 8 : mv.to + 8;
      captured = bd[capSq];
      bd[capSq] = '';
    }

    if (mv.promo) {
      bd[mv.to] = color === 'w' ? mv.promo.toUpperCase() : mv.promo.toLowerCase();
    } else {
      bd[mv.to] = p;
    }

    if (mv.castle === 'K') {
      var rRow = color === 'w' ? 0 : 7;
      bd[sqIndex(rRow, 5)] = bd[sqIndex(rRow, 7)];
      bd[sqIndex(rRow, 7)] = '';
    } else if (mv.castle === 'Q') {
      var qRow = color === 'w' ? 0 : 7;
      bd[sqIndex(qRow, 3)] = bd[sqIndex(qRow, 0)];
      bd[sqIndex(qRow, 0)] = '';
    }

    var c = this.castling;
    if (p === 'K') c = c.replace('K', '').replace('Q', '');
    if (p === 'k') c = c.replace('k', '').replace('q', '');
    if (mv.from === 0 || mv.to === 0) c = c.replace('Q', '');
    if (mv.from === 7 || mv.to === 7) c = c.replace('K', '');
    if (mv.from === 56 || mv.to === 56) c = c.replace('q', '');
    if (mv.from === 63 || mv.to === 63) c = c.replace('k', '');
    this.castling = c;

    if ((p === 'P' || p === 'p') && Math.abs(sqRank(mv.to) - sqRank(mv.from)) === 2) {
      this.ep = (mv.from + mv.to) >> 1;
    } else {
      this.ep = -1;
    }

    if (p === 'P' || p === 'p' || captured) this.halfmove = 0;
    else this.halfmove += 1;

    if (color === 'b') this.fullmove += 1;
    this.turn = opp;
  };

  ChessBoard.prototype.pseudoMoves = function () {
    var moves = [];
    var bd = this.board;
    var color = this.turn;
    var opp = color === 'w' ? 'b' : 'w';

    for (var sq = 0; sq < 64; sq++) {
      var p = bd[sq];
      if (!p || pieceColor(p) !== color) continue;
      var pt = p.toUpperCase();
      var r = sqRank(sq), f = sqFile(sq);

      if (pt === 'P') {
        var dir = color === 'w' ? 1 : -1;
        var startR = color === 'w' ? 1 : 6;
        var promoR = color === 'w' ? 7 : 0;
        var nr = r + dir;
        if (nr >= 0 && nr < 8) {
          var fwd = sqIndex(nr, f);
          if (!bd[fwd]) {
            if (nr === promoR) {
              ['q', 'r', 'b', 'n'].forEach(function (pr) {
                moves.push({ from: sq, to: fwd, piece: 'P', promo: pr, capture: false });
              });
            } else {
              moves.push({ from: sq, to: fwd, piece: 'P', capture: false });
              if (r === startR) {
                var fwd2 = sqIndex(r + 2 * dir, f);
                if (!bd[fwd2]) {
                  moves.push({ from: sq, to: fwd2, piece: 'P', capture: false });
                }
              }
            }
          }
          for (var df = -1; df <= 1; df += 2) {
            var nf = f + df;
            if (nf < 0 || nf >= 8) continue;
            var cap = sqIndex(nr, nf);
            if (bd[cap] && pieceColor(bd[cap]) === opp) {
              if (nr === promoR) {
                ['q', 'r', 'b', 'n'].forEach(function (pr) {
                  moves.push({ from: sq, to: cap, piece: 'P', promo: pr, capture: true });
                });
              } else {
                moves.push({ from: sq, to: cap, piece: 'P', capture: true });
              }
            } else if (cap === this.ep) {
              moves.push({ from: sq, to: cap, piece: 'P', capture: true, epCapture: true });
            }
          }
        }
      } else if (pt === 'N') {
        for (var ni = 0; ni < KNIGHT_D.length; ni++) {
          var knr = r + KNIGHT_D[ni][0], knf = f + KNIGHT_D[ni][1];
          if (knr < 0 || knr >= 8 || knf < 0 || knf >= 8) continue;
          var kto = sqIndex(knr, knf);
          if (!bd[kto] || pieceColor(bd[kto]) === opp) {
            moves.push({ from: sq, to: kto, piece: 'N', capture: !!bd[kto] });
          }
        }
      } else if (pt === 'K') {
        for (var ki = 0; ki < KING_D.length; ki++) {
          var kr = r + KING_D[ki][0], kf = f + KING_D[ki][1];
          if (kr < 0 || kr >= 8 || kf < 0 || kf >= 8) continue;
          var to = sqIndex(kr, kf);
          if (!bd[to] || pieceColor(bd[to]) === opp) {
            moves.push({ from: sq, to: to, piece: 'K', capture: !!bd[to] });
          }
        }
        var homeR = color === 'w' ? 0 : 7;
        if (r === homeR && f === 4 && !this.isSquareAttacked(sq, opp)) {
          var kFlag = color === 'w' ? 'K' : 'k';
          var qFlag = color === 'w' ? 'Q' : 'q';
          if (
            this.castling.indexOf(kFlag) >= 0 &&
            !bd[sqIndex(homeR, 5)] && !bd[sqIndex(homeR, 6)] &&
            !this.isSquareAttacked(sqIndex(homeR, 5), opp) &&
            !this.isSquareAttacked(sqIndex(homeR, 6), opp)
          ) {
            moves.push({ from: sq, to: sqIndex(homeR, 6), piece: 'K', capture: false, castle: 'K' });
          }
          if (
            this.castling.indexOf(qFlag) >= 0 &&
            !bd[sqIndex(homeR, 3)] && !bd[sqIndex(homeR, 2)] && !bd[sqIndex(homeR, 1)] &&
            !this.isSquareAttacked(sqIndex(homeR, 3), opp) &&
            !this.isSquareAttacked(sqIndex(homeR, 2), opp)
          ) {
            moves.push({ from: sq, to: sqIndex(homeR, 2), piece: 'K', capture: false, castle: 'Q' });
          }
        }
      } else {
        var dirs = pt === 'B' ? BISHOP_D : (pt === 'R' ? ROOK_D : QUEEN_D);
        for (var di = 0; di < dirs.length; di++) {
          var sdr = dirs[di][0], sdf = dirs[di][1];
          var sr = r + sdr, sf = f + sdf;
          while (sr >= 0 && sr < 8 && sf >= 0 && sf < 8) {
            var sto = sqIndex(sr, sf);
            if (!bd[sto]) {
              moves.push({ from: sq, to: sto, piece: pt, capture: false });
            } else {
              if (pieceColor(bd[sto]) === opp) {
                moves.push({ from: sq, to: sto, piece: pt, capture: true });
              }
              break;
            }
            sr += sdr; sf += sdf;
          }
        }
      }
    }
    return moves;
  };

  ChessBoard.prototype.legalMovesRaw = function () {
    var pseudo = this.pseudoMoves();
    var color = this.turn;
    var saved = this.cloneState();
    var legal = [];
    for (var i = 0; i < pseudo.length; i++) {
      this.applyMoveRaw(pseudo[i]);
      if (!this.inCheck(color)) {
        legal.push(pseudo[i]);
      }
      this.restoreState(saved);
    }
    return legal;
  };

  ChessBoard.prototype.legalMoves = function () {
    var legal = this.legalMovesRaw();
    var saved = this.cloneState();
    var out = [];
    for (var i = 0; i < legal.length; i++) {
      var mv = legal[i];
      var baseSan = '';
      if (mv.castle === 'K') {
        baseSan = 'O-O';
      } else if (mv.castle === 'Q') {
        baseSan = 'O-O-O';
      } else if (mv.piece === 'P') {
        if (mv.capture) baseSan += FILES[sqFile(mv.from)] + 'x';
        baseSan += sqName(mv.to);
        if (mv.promo) baseSan += '=' + mv.promo.toUpperCase();
      } else {
        baseSan += mv.piece;
        var sameDest = [];
        for (var j = 0; j < legal.length; j++) {
          if (j !== i && legal[j].piece === mv.piece && legal[j].to === mv.to) {
            sameDest.push(legal[j]);
          }
        }
        if (sameDest.length > 0) {
          var sameFile = sameDest.some(function (o) { return sqFile(o.from) === sqFile(mv.from); });
          var sameRank = sameDest.some(function (o) { return sqRank(o.from) === sqRank(mv.from); });
          if (!sameFile) baseSan += FILES[sqFile(mv.from)];
          else if (!sameRank) baseSan += RANKS[sqRank(mv.from)];
          else baseSan += sqName(mv.from);
        }
        if (mv.capture) baseSan += 'x';
        baseSan += sqName(mv.to);
      }

      this.applyMoveRaw(mv);
      var suffix = '';
      if (this.inCheck(this.turn)) {
        var replies = this.legalMovesRaw();
        suffix = replies.length === 0 ? '#' : '+';
      }
      this.restoreState(saved);

      out.push({
        from: mv.from,
        to: mv.to,
        uci: sqName(mv.from) + sqName(mv.to) + (mv.promo || ''),
        san: baseSan + suffix,
        piece: mv.piece,
        capture: mv.capture,
        promo: mv.promo || '',
        castle: mv.castle || '',
        epCapture: !!mv.epCapture,
      });
    }
    return out;
  };

  ChessBoard.prototype.pushMoveObj = function (mv) {
    var prev = this.cloneState();
    this.applyMoveRaw(mv);
    this.history.push({ mv: mv, prev: prev });
    return mv;
  };

  ChessBoard.prototype.pushSan = function (san) {
    var clean = san.trim();
    var moves = this.legalMoves();
    for (var i = 0; i < moves.length; i++) {
      if (moves[i].san === clean) return this.pushMoveObj(moves[i]);
    }
    var bare = clean.replace(/[+#]$/, '');
    for (var j = 0; j < moves.length; j++) {
      if (moves[j].san.replace(/[+#]$/, '') === bare) return this.pushMoveObj(moves[j]);
    }
    return null;
  };

  ChessBoard.prototype.pushUci = function (uci) {
    var clean = uci.trim().toLowerCase();
    var moves = this.legalMoves();
    for (var i = 0; i < moves.length; i++) {
      if (moves[i].uci === clean) return this.pushMoveObj(moves[i]);
    }
    return null;
  };

  ChessBoard.prototype.undo = function () {
    if (this.history.length === 0) return null;
    var last = this.history.pop();
    this.restoreState(last.prev);
    return last.mv;
  };

  ChessBoard.prototype.loadPgn = function (pgnStr) {
    this.reset();
    var s = pgnStr.replace(/^;/, '').trim();
    if (!s) return true;
    var toks = s.split(/\s+/);
    for (var i = 0; i < toks.length; i++) {
      var t = toks[i];
      if (t.indexOf('.') >= 0) t = t.slice(t.indexOf('.') + 1);
      if (!t || t === '*' || t === '1-0' || t === '0-1' || t === '1/2-1/2') continue;
      if (!this.pushSan(t)) return false;
    }
    return true;
  };

  ChessBoard.prototype.toPgnPrefix = function () {
    var out = ';';
    for (var i = 0; i < this.history.length; i++) {
      if (i % 2 === 0) {
        out += String((i >> 1) + 1) + '.' + this.history[i].mv.san + ' ';
      } else {
        out += this.history[i].mv.san + ' ';
      }
    }
    if (this.history.length % 2 === 0) {
      out += String((this.history.length >> 1) + 1) + '.';
    }
    return out;
  };

  ChessBoard.prototype.gameStatus = function () {
    var moves = this.legalMovesRaw();
    if (moves.length === 0) {
      if (this.inCheck(this.turn)) {
        return this.turn === 'w' ? 'checkmate_black_wins' : 'checkmate_white_wins';
      }
      return 'stalemate';
    }
    return 'ongoing';
  };

  /* ============================================================================
   * 2. Float64 sparse outer-interpreter executor
   * ============================================================================ */

  var CHESS_CHARS = ' #+-.0123456789;=BKNOQRabcdefghx';
  var STOI = Object.create(null);
  for (var ci = 0; ci < CHESS_CHARS.length; ci++) {
    STOI[CHESS_CHARS[ci]] = ci;
  }

  var EPS_LIN = 1e-2;
  var RICH = [1.5, -0.6, 0.1];
  var SQRT_2_OVER_PI = Math.sqrt(2.0 / Math.PI);

  function layerNorm(x, out, d, eps) {
    var sum = 0.0;
    for (var i = 0; i < d; i++) sum += x[i];
    var mean = sum / d;
    var vsum = 0.0;
    for (var j = 0; j < d; j++) {
      var diff = x[j] - mean;
      out[j] = diff;
      vsum += diff * diff;
    }
    var inv = 1.0 / Math.sqrt(vsum / d + eps);
    for (var k = 0; k < d; k++) out[k] *= inv;
  }

  function geluTanhInPlace(x, n) {
    for (var i = 0; i < n; i++) {
      var z = x[i];
      x[i] = 0.5 * z * (1.0 + Math.tanh(SQRT_2_OVER_PI * (z + 0.044715 * z * z * z)));
    }
  }

  function softmaxLogits(logits) {
    var n = logits.length;
    var maxL = -Infinity;
    for (var i = 0; i < n; i++) {
      if (logits[i] > maxL) maxL = logits[i];
    }
    var probs = new Float64Array(n);
    var sum = 0.0;
    for (var j = 0; j < n; j++) {
      var e = Math.exp(logits[j] - maxL);
      probs[j] = e;
      sum += e;
    }
    var inv = 1.0 / sum;
    for (var k = 0; k < n; k++) probs[k] *= inv;
    return probs;
  }

  /**
   * 6-head Richardson (order 3) softmax attention over `rows` prompt weight rows + 1 zero-sum anchor.
   */
  function outerRichardsonMatvec(mat, u, out) {
    var rows = mat.rows;
    var cols = mat.cols;
    var rho = mat.rho;
    var bias = mat.bias;
    var N = rows + 1;
    var eps = EPS_LIN;
    var Zp1 = 1.0, Zm1 = 1.0, Zp2 = 1.0, Zm2 = 1.0, Zp3 = 1.0, Zm3 = 1.0;

    if (mat.kind === 'f64') {
      var W = mat.w;
      for (var r = 0; r < rows; r++) {
        var s = bias ? bias[r] : 0.0;
        var off = r * cols;
        for (var c = 0; c < cols; c++) s += W[off + c] * u[c];
        s /= rho[r];
        out[r] = s;
        var e1 = Math.exp(eps * s), em1 = 1.0 / e1;
        var e2 = e1 * e1, em2 = em1 * em1;
        var e3 = e2 * e1, em3 = em2 * em1;
        Zp1 += e1; Zm1 += em1; Zp2 += e2; Zm2 += em2; Zp3 += e3; Zm3 += em3;
      }
    } else if (mat.kind === 'i8' || mat.kind === 'i16') {
      var Wi = mat.w;
      var sc = mat.qscale;
      for (var r2 = 0; r2 < rows; r2++) {
        var acc = 0.0;
        var off2 = r2 * cols;
        for (var c2 = 0; c2 < cols; c2++) acc += Wi[off2 + c2] * u[c2];
        var s2 = (acc * sc[r2] + (bias ? bias[r2] : 0.0)) / rho[r2];
        out[r2] = s2;
        var e1b = Math.exp(eps * s2), em1b = 1.0 / e1b;
        var e2b = e1b * e1b, em2b = em1b * em1b;
        var e3b = e2b * e1b, em3b = em2b * em1b;
        Zp1 += e1b; Zm1 += em1b; Zp2 += e2b; Zm2 += em2b; Zp3 += e3b; Zm3 += em3b;
      }
    }

    var c1 = (RICH[0] * N) / (2.0 * eps);
    var c2 = (RICH[1] * N) / (4.0 * eps);
    var c3 = (RICH[2] * N) / (6.0 * eps);
    var iZp1 = 1.0 / Zp1, iZm1 = 1.0 / Zm1;
    var iZp2 = 1.0 / Zp2, iZm2 = 1.0 / Zm2;
    var iZp3 = 1.0 / Zp3, iZm3 = 1.0 / Zm3;
    for (var r3 = 0; r3 < rows; r3++) {
      var s3 = out[r3];
      var e1c = Math.exp(eps * s3), em1c = 1.0 / e1c;
      var e2c = e1c * e1c, em2c = em1c * em1c;
      var e3c = e2c * e1c, em3c = em2c * em1c;
      out[r3] = (c1 * ((e1c - 1.0) * iZp1 - (em1c - 1.0) * iZm1) +
                 c2 * ((e2c - 1.0) * iZp2 - (em2c - 1.0) * iZm2) +
                 c3 * ((e3c - 1.0) * iZp3 - (em3c - 1.0) * iZm3)) * rho[r3];
    }
  }

  function OuterChessInterpreter(model) {
    this.meta = model.meta || null;
    this.cfg = model.cfg;
    this.wte = model.wte;
    this.wpe = model.wpe;
    this.layers = model.layers;
    this.unembed = model.unembed;
    var d = this.cfg.d;
    var dff = this.cfg.dff;
    var L = this.cfg.L;
    var n = this.cfg.n_ctx;
    this.x = new Float64Array(d);
    this.xn = new Float64Array(d);
    this.qkv = new Float64Array(3 * d);
    this.attnOut = new Float64Array(d);
    this.projOut = new Float64Array(d);
    this.fcOut = new Float64Array(dff);
    this.logits = new Float64Array(this.cfg.V);
    this.scores = new Float64Array(n);
    this.K = new Array(L);
    this.V = new Array(L);
    for (var l = 0; l < L; l++) {
      this.K[l] = new Float64Array(n * d);
      this.V[l] = new Float64Array(n * d);
    }
    this.pos = 0;
    this.cachedIds = [];
  }

  OuterChessInterpreter.prototype.reset = function () {
    this.pos = 0;
    this.cachedIds = [];
  };

  OuterChessInterpreter.prototype.truncate = function (nSave) {
    this.pos = nSave;
    this.cachedIds.length = nSave;
  };

  OuterChessInterpreter.prototype.stepToken = function (tokId) {
    var cfg = this.cfg;
    var d = cfg.d, L = cfg.L, H = cfg.H, dh = cfg.dh, dff = cfg.dff, eps = cfg.eps;
    var pos = this.pos;
    if (pos >= cfg.n_ctx) throw new Error('Context length exceeded (' + cfg.n_ctx + ' chars)');

    var x = this.x, xn = this.xn;
    var wteOff = tokId * d, wpeOff = pos * d;
    for (var i = 0; i < d; i++) x[i] = this.wte[wteOff + i] + this.wpe[wpeOff + i];

    var invSqrtDh = 1.0 / Math.sqrt(dh);
    var T = pos + 1;

    for (var l = 0; l < L; l++) {
      var ly = this.layers[l];
      layerNorm(x, xn, d, eps);
      outerRichardsonMatvec(ly.cattn, xn, this.qkv);

      var Kl = this.K[l], Vl = this.V[l];
      var kvOff = pos * d;
      for (var i2 = 0; i2 < d; i2++) {
        Kl[kvOff + i2] = this.qkv[d + i2];
        Vl[kvOff + i2] = this.qkv[2 * d + i2];
      }

      for (var h = 0; h < H; h++) {
        var hOff = h * dh;
        var maxS = -Infinity;
        for (var t = 0; t < T; t++) {
          var s = 0.0;
          var tOff = t * d + hOff;
          for (var j = 0; j < dh; j++) s += this.qkv[hOff + j] * Kl[tOff + j];
          s *= invSqrtDh;
          this.scores[t] = s;
          if (s > maxS) maxS = s;
        }
        var zSum = 0.0;
        for (var t2 = 0; t2 < T; t2++) {
          var ev = Math.exp(this.scores[t2] - maxS);
          this.scores[t2] = ev;
          zSum += ev;
        }
        var invZ = 1.0 / zSum;
        for (var j2 = 0; j2 < dh; j2++) {
          var acc = 0.0;
          for (var t3 = 0; t3 < T; t3++) acc += this.scores[t3] * Vl[t3 * d + hOff + j2];
          this.attnOut[hOff + j2] = acc * invZ;
        }
      }

      outerRichardsonMatvec(ly.cproj, this.attnOut, this.projOut);
      for (var i3 = 0; i3 < d; i3++) x[i3] += this.projOut[i3];

      layerNorm(x, xn, d, eps);
      outerRichardsonMatvec(ly.fc, xn, this.fcOut);
      geluTanhInPlace(this.fcOut, dff);

      outerRichardsonMatvec(ly.mproj, this.fcOut, this.projOut);
      for (var i4 = 0; i4 < d; i4++) x[i4] += this.projOut[i4];
    }

    layerNorm(x, xn, d, eps);
    outerRichardsonMatvec(this.unembed, xn, this.logits);
    this.pos = pos + 1;
    this.cachedIds.push(tokId);
    return this.logits;
  };

  OuterChessInterpreter.prototype.prefillPGN = function (pgnStr, onProgress) {
    var ids = new Array(pgnStr.length);
    for (var i = 0; i < pgnStr.length; i++) {
      var id = STOI[pgnStr[i]];
      if (id === undefined) throw new Error('Invalid PGN character: ' + pgnStr[i]);
      ids[i] = id;
    }
    var common = 0;
    var limit = Math.min(this.cachedIds.length, ids.length);
    while (common < limit && this.cachedIds[common] === ids[common]) common++;
    if (common === ids.length && common > 0) common = ids.length - 1;
    this.truncate(common);
    var totalSteps = ids.length - common;
    this.lastPrefillStats = { cachedChars: common, newChars: totalSteps, totalChars: ids.length };
    var lastLogits = null;
    for (var j = common; j < ids.length; j++) {
      lastLogits = this.stepToken(ids[j]);
      if (onProgress && totalSteps >= 12 && ((j - common + 1) % 8 === 0 || j + 1 === ids.length)) {
        onProgress(j - common + 1, totalSteps);
      }
    }
    return lastLogits;
  };

  /* ============================================================================
   * 3. LILC-v1 binary loader + unfiltered greedy + exact best-first legal scorer
   * ============================================================================ */

  function parseLilcBinary(arrayBuffer) {
    var bytes = new Uint8Array(arrayBuffer);
    if (
      bytes.length < 8 ||
      bytes[0] !== 76 || bytes[1] !== 73 || bytes[2] !== 76 || bytes[3] !== 67
    ) {
      throw new Error('Invalid LILC binary header');
    }
    var view = new DataView(arrayBuffer, bytes.byteOffset, bytes.byteLength);
    var jsonLen = view.getUint32(4, true);
    var jsonBytes = bytes.subarray(8, 8 + jsonLen);
    var decoder = typeof TextDecoder !== 'undefined' ? new TextDecoder('utf-8') : null;
    var hdrText = decoder ? decoder.decode(jsonBytes) : Buffer.from(jsonBytes).toString('utf8');
    var meta = JSON.parse(hdrText);

    var tensors = Object.create(null);
    var tensorDtypes = Object.create(null);
    var offset = 8 + jsonLen;
    for (var i = 0; i < meta.tensors.length; i++) {
      var t = meta.tensors[i];
      var slice = bytes.subarray(offset, offset + t.bytes);
      offset += t.bytes;
      tensorDtypes[t.name] = t.dtype;
      if (t.dtype === 'f64') {
        var aligned = new ArrayBuffer(t.bytes);
        new Uint8Array(aligned).set(slice);
        tensors[t.name] = new Float64Array(aligned);
      } else if (t.dtype === 'i16') {
        var aligned16 = new ArrayBuffer(t.bytes);
        new Uint8Array(aligned16).set(slice);
        tensors[t.name] = new Int16Array(aligned16);
      } else if (t.dtype === 'i8') {
        tensors[t.name] = new Int8Array(slice.buffer, slice.byteOffset, slice.byteLength);
      } else {
        throw new Error('Unsupported tensor dtype: ' + t.dtype);
      }
    }

    function readMat(name, rows, cols) {
      return {
        kind: tensorDtypes[name + '.w'] || 'i8',
        rows: rows,
        cols: cols,
        w: tensors[name + '.w'],
        qscale: tensors[name + '.qscale'],
        bias: tensors[name + '.bias'],
        rho: tensors[name + '.rho'],
      };
    }

    var cfg = meta.cfg;
    var layers = new Array(cfg.L);
    for (var l = 0; l < cfg.L; l++) {
      layers[l] = {
        cattn: readMat('cattn' + l, 3 * cfg.d, cfg.d),
        cproj: readMat('cproj' + l, cfg.d, cfg.d),
        fc: readMat('fc' + l, cfg.dff, cfg.d),
        mproj: readMat('mproj' + l, cfg.d, cfg.dff),
      };
    }
    return {
      meta: meta,
      cfg: cfg,
      wte: tensors.wte,
      wpe: tensors.wpe,
      layers: layers,
      unembed: readMat('unembed', cfg.V, cfg.d),
    };
  }

  function gunzipBuffer(uint8Bytes) {
    if (typeof DecompressionStream !== 'undefined') {
      var ds = new DecompressionStream('gzip');
      var stream = new Response(uint8Bytes).body.pipeThrough(ds);
      return new Response(stream).arrayBuffer();
    }
    if (typeof require === 'function') {
      var zlib = require('zlib');
      var raw = zlib.gunzipSync(Buffer.from(uint8Bytes));
      return Promise.resolve(raw.buffer.slice(raw.byteOffset, raw.byteOffset + raw.byteLength));
    }
    return Promise.reject(new Error('No gzip decompression API available'));
  }

  function fetchLilcGzip(url, onProgress) {
    return fetch(url).then(function (resp) {
      if (!resp.ok) throw new Error('HTTP ' + resp.status + ' loading ' + url);
      var total = parseInt(resp.headers.get('Content-Length') || '0', 10);
      var reader = resp.body.getReader();
      var chunks = [];
      var loaded = 0;
      function pump() {
        return reader.read().then(function (res) {
          if (res.done) {
            var gz = new Uint8Array(loaded);
            var pos = 0;
            for (var i = 0; i < chunks.length; i++) {
              gz.set(chunks[i], pos);
              pos += chunks[i].length;
            }
            return gunzipBuffer(gz).then(parseLilcBinary);
          }
          chunks.push(res.value);
          loaded += res.value.byteLength;
          if (onProgress) onProgress(loaded, total);
          return pump();
        });
      }
      return pump();
    });
  }

  function runPrediction(interp, pgnPrefix, topK, onProgress) {
    var K = topK || 5;
    var now = typeof performance !== 'undefined' ? function () { return performance.now(); } : Date.now;
    var tStart = now();

    // Derive legal moves purely from PGN text (board state is never fed to the interpreter).
    var bd = new ChessBoard();
    var validPgn = bd.loadPgn(pgnPrefix);
    var legalObjs = validPgn ? bd.legalMoves() : [];
    var sanToUci = Object.create(null);
    var bareToObj = Object.create(null);
    for (var i = 0; i < legalObjs.length; i++) {
      sanToUci[legalObjs[i].san] = legalObjs[i].uci;
      bareToObj[legalObjs[i].san.replace(/[+#]$/, '')] = legalObjs[i];
    }

    // 1. Unfiltered greedy generation (no legality mask).
    var firstLogits = interp.prefillPGN(pgnPrefix, onProgress);
    var basePos = interp.pos;
    var firstProbs = softmaxLogits(firstLogits);

    var written = '';
    var charProbs = [];
    var greedyProb = 1.0;
    var curProbs = firstProbs;
    for (var step = 0; step < 10; step++) {
      var bestId = 0;
      var bestP = curProbs[0];
      for (var v = 1; v < curProbs.length; v++) {
        if (curProbs[v] > bestP) { bestP = curProbs[v]; bestId = v; }
      }
      var ch = CHESS_CHARS[bestId];
      greedyProb *= bestP;
      charProbs.push({ ch: ch, prob: bestP });
      written += ch;
      if (ch === ' ' || ch === '#') break;
      if (interp.pos >= interp.cfg.n_ctx) break;
      curProbs = softmaxLogits(interp.stepToken(bestId));
    }
    var greedyMs = now() - tStart;
    var bestSan = written.replace(/ $/, '');
    var bestLegal = Object.prototype.hasOwnProperty.call(sanToUci, bestSan);
    var bestUci = bestLegal ? sanToUci[bestSan] : '';
    if (!bestLegal && Object.prototype.hasOwnProperty.call(bareToObj, bestSan.replace(/[+#]$/, ''))) {
      // Exact SAN with missing/extra check marker: still treat as exact match only if strict SAN matches.
      bestLegal = false;
    }

    // 2. Exact best-first character-product probability search over all legal SAN moves.
    var rootTrie = { children: Object.create(null), san: null };
    for (var li = 0; li < legalObjs.length; li++) {
      var lsan = legalObjs[li].san;
      var seq = lsan.charAt(lsan.length - 1) === '#' ? lsan : lsan + ' ';
      var node = rootTrie;
      for (var sc = 0; sc < seq.length; sc++) {
        var tch = seq[sc];
        if (!node.children[tch]) node.children[tch] = { children: Object.create(null), san: null };
        node = node.children[tch];
      }
      node.san = lsan;
    }

    var queue = [];
    var firstKeys = Object.keys(rootTrie.children);
    for (var fk = 0; fk < firstKeys.length; fk++) {
      var fch = firstKeys[fk];
      var fid = STOI[fch];
      if (fid === undefined) continue;
      queue.push({ prob: firstProbs[fid], prefixIds: [fid], node: rootTrie.children[fch] });
    }

    var topMoves = [];
    while (queue.length > 0 && topMoves.length < K) {
      var bIdx = 0;
      for (var q = 1; q < queue.length; q++) {
        if (queue[q].prob > queue[bIdx].prob) bIdx = q;
      }
      var item = queue.splice(bIdx, 1)[0];
      if (item.node.san !== null) {
        topMoves.push({
          san: item.node.san,
          uci: sanToUci[item.node.san] || '',
          prob: item.prob,
          legal: true,
        });
        continue;
      }
      var cKeys = Object.keys(item.node.children);
      if (cKeys.length === 0) continue;

      var match = 0;
      var pIds = item.prefixIds;
      while (
        match < pIds.length &&
        basePos + match < interp.cachedIds.length &&
        interp.cachedIds[basePos + match] === pIds[match]
      ) {
        match++;
      }
      if (match === pIds.length && match > 0) match = pIds.length - 1;
      interp.truncate(basePos + match);
      var logits = null;
      for (var s = match; s < pIds.length; s++) {
        if (interp.pos >= interp.cfg.n_ctx) break;
        logits = interp.stepToken(pIds[s]);
      }
      if (!logits) continue;
      var probs = softmaxLogits(logits);
      for (var ck = 0; ck < cKeys.length; ck++) {
        var nch = cKeys[ck];
        var nid = STOI[nch];
        if (nid === undefined) continue;
        queue.push({
          prob: item.prob * probs[nid],
          prefixIds: pIds.concat([nid]),
          node: item.node.children[nch],
        });
      }
    }

    interp.truncate(basePos);
    var totalMs = now() - tStart;
    var pstats = interp.lastPrefillStats || { cachedChars: 0, newChars: pgnPrefix.length, totalChars: pgnPrefix.length };

    return {
      model_id: interp.meta ? interp.meta.id : '',
      pgn_prefix: pgnPrefix,
      raw_chars: written,
      best_san: bestSan,
      best_uci: bestUci,
      best_legal: bestLegal,
      best_prob: greedyProb,
      char_probs: charProbs,
      top_moves: topMoves,
      ms: greedyMs,
      total_ms: totalMs,
      cached_chars: pstats.cachedChars,
      prefill_chars: pstats.newChars,
      was_cold_prefill: pstats.newChars > 16,
    };
  }

  /* ============================================================================
   * 4. Dual-mode async engine (Web Worker in browser, direct fallback in Node)
   * ============================================================================ */

  function ChessInterpEngine(options) {
    var opts = options || {};
    this.workerUrl = opts.workerUrl || null;
    this.worker = null;
    this.localModels = Object.create(null);
    this.pending = Object.create(null);
    this.nextReqId = 1;

    if (this.workerUrl && typeof Worker !== 'undefined') {
      try {
        this.worker = new Worker(this.workerUrl);
        var selfRef = this;
        this.worker.onmessage = function (ev) {
          var msg = ev.data;
          var entry = selfRef.pending[msg.id];
          if (!entry) return;
          if (msg.type === 'progress') {
            if (entry.onProgress) entry.onProgress(msg.loaded, msg.total);
            return;
          }
          delete selfRef.pending[msg.id];
          if (msg.type === 'error') entry.reject(new Error(msg.error));
          else entry.resolve(msg.result);
        };
        this.worker.onerror = function (err) {
          var keys = Object.keys(selfRef.pending);
          for (var i = 0; i < keys.length; i++) {
            selfRef.pending[keys[i]].reject(new Error(err.message || 'Worker error'));
            delete selfRef.pending[keys[i]];
          }
        };
      } catch (_e) {
        this.worker = null;
      }
    }
  }

  ChessInterpEngine.prototype._sendWorker = function (payload, onProgress, transfer) {
    var selfRef = this;
    return new Promise(function (resolve, reject) {
      var id = selfRef.nextReqId++;
      selfRef.pending[id] = { resolve: resolve, reject: reject, onProgress: onProgress };
      payload.id = id;
      if (transfer) selfRef.worker.postMessage(payload, transfer);
      else selfRef.worker.postMessage(payload);
    });
  };

  ChessInterpEngine.prototype.loadModel = function (modelId, urlOrBuffer, onProgress) {
    var selfRef = this;
    if (this.worker) {
      if (typeof urlOrBuffer === 'string') {
        return this._sendWorker({ type: 'load_url', modelId: modelId, url: urlOrBuffer }, onProgress);
      }
      var buf = urlOrBuffer instanceof ArrayBuffer ? urlOrBuffer : urlOrBuffer.buffer;
      return this._sendWorker({ type: 'load_buffer', modelId: modelId, buffer: buf }, onProgress, [buf]);
    }
    if (this.localModels[modelId]) {
      return Promise.resolve(this.localModels[modelId].meta);
    }
    var p = typeof urlOrBuffer === 'string'
      ? fetchLilcGzip(urlOrBuffer, onProgress)
      : Promise.resolve(parseLilcBinary(urlOrBuffer));
    return p.then(function (model) {
      selfRef.localModels[modelId] = new OuterChessInterpreter(model);
      return model.meta;
    });
  };

  ChessInterpEngine.prototype.predict = function (modelId, pgnPrefix, topK, onProgress) {
    if (this.worker) {
      return this._sendWorker({ type: 'predict', modelId: modelId, pgnPrefix: pgnPrefix, topK: topK || 5 }, onProgress);
    }
    var interp = this.localModels[modelId];
    if (!interp) return Promise.reject(new Error('Model not loaded: ' + modelId));
    return Promise.resolve(runPrediction(interp, pgnPrefix, topK || 5, onProgress));
  };

  ChessInterpEngine.prototype.terminate = function () {
    if (this.worker) {
      this.worker.terminate();
      this.worker = null;
    }
  };

  /* ============================================================================
   * 5. Worker entrypoint (active only when loaded via `new Worker(...)`)
   * ============================================================================ */

  var isWorker = typeof importScripts === 'function' && typeof window === 'undefined';
  if (isWorker) {
    var workerModels = Object.create(null);
    self.onmessage = function (ev) {
      var msg = ev.data;
      if (msg.type === 'load_url') {
        if (workerModels[msg.modelId]) {
          self.postMessage({ id: msg.id, type: 'ok', result: workerModels[msg.modelId].meta });
          return;
        }
        fetchLilcGzip(msg.url, function (loaded, total) {
          self.postMessage({ id: msg.id, type: 'progress', loaded: loaded, total: total });
        }).then(function (model) {
          workerModels[msg.modelId] = new OuterChessInterpreter(model);
          self.postMessage({ id: msg.id, type: 'ok', result: model.meta });
        }).catch(function (err) {
          self.postMessage({ id: msg.id, type: 'error', error: String(err && err.message ? err.message : err) });
        });
      } else if (msg.type === 'load_buffer') {
        try {
          var model = parseLilcBinary(msg.buffer);
          workerModels[msg.modelId] = new OuterChessInterpreter(model);
          self.postMessage({ id: msg.id, type: 'ok', result: model.meta });
        } catch (err) {
          self.postMessage({ id: msg.id, type: 'error', error: String(err && err.message ? err.message : err) });
        }
      } else if (msg.type === 'predict') {
        try {
          var interp = workerModels[msg.modelId];
          if (!interp) throw new Error('Model not loaded: ' + msg.modelId);
          var res = runPrediction(interp, msg.pgnPrefix, msg.topK || 5, function (done, total) {
            self.postMessage({ id: msg.id, type: 'progress', loaded: done, total: total });
          });
          self.postMessage({ id: msg.id, type: 'ok', result: res });
        } catch (err) {
          self.postMessage({ id: msg.id, type: 'error', error: String(err && err.message ? err.message : err) });
        }
      }
    };
    return;
  }

  var api = {
    CHESS_CHARS: CHESS_CHARS,
    STOI: STOI,
    ChessBoard: ChessBoard,
    OuterChessInterpreter: OuterChessInterpreter,
    ChessInterpEngine: ChessInterpEngine,
    parseLilcBinary: parseLilcBinary,
    fetchLilcGzip: fetchLilcGzip,
    runPrediction: runPrediction,
  };
  if (typeof module !== 'undefined' && module.exports) module.exports = api;
  else root.ChessInterpAPI = api;
})(typeof globalThis !== 'undefined' ? globalThis : self);
