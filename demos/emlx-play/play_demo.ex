defmodule PlayDemo.Backend do
  @moduledoc """
  Lazy Nx.Backend proxy that keeps VirtIO-Metal idle in the warm snapshot
  and starts EMLX against the live browser WebGPU device on first tensor use.
  """

  def init(_opts), do: []

  defp activate_and_delegate(fun, args) do
    dev = PlayDemo.ensure_emlx!()
    apply(EMLX.Backend, fun, args ++ [[device: dev]])
  end

  def from_binary(out, binary, _opts) do
    activate_and_delegate(:from_binary, [out, binary])
  end

  def constant(out, scalar, _opts) do
    activate_and_delegate(:constant, [out, scalar])
  end

  def iota(out, axis, _opts) do
    activate_and_delegate(:iota, [out, axis])
  end

  def eye(out, _opts) do
    activate_and_delegate(:eye, [out])
  end

  def backend_copy(tensor, backend, opts) do
    PlayDemo.ensure_emlx!()
    EMLX.Backend.backend_copy(tensor, backend, opts)
  end

  def backend_transfer(tensor, backend, opts) do
    PlayDemo.ensure_emlx!()
    EMLX.Backend.backend_transfer(tensor, backend, opts)
  end

  def backend_deallocate(_tensor), do: :ok

  def to_binary(_tensor, _limit) do
    raise "PlayDemo.Backend does not hold live tensor buffers"
  end

  def inspect(_tensor, inspect_opts) do
    Inspect.Algebra.color("PlayDemo.Backend (lazy EMLX)", :atom, inspect_opts)
  end
end

defmodule PlayDemo do
  @moduledoc """
  Interactive Elixir + Nx + EMLX showcase for play.kido.sh.

  Provides five single-call demos:
    * PlayDemo.gpt("To be, or ")  - 2-layer character-level Transformer on EMLX
    * PlayDemo.train_spiral()     - Reverse-mode Nx.Defn.grad MLP on 2D spirals
    * PlayDemo.julia()            - True-color ANSI Julia set fractal on EMLX GPU
    * PlayDemo.svd()              - Zero-GPL Accelerate.framework SVD + GPU matmul
    * PlayDemo.device()           - EMLX.device_info(:gpu) Metal/WebGPU summary
  """

  import Nx.Defn

  @n_head 4
  @head_dim 16
  @block_size 64
  @inv_sqrt_head_dim 0.25

  @reset "\e[0m"
  @bold "\e[1m"
  @dim "\e[2m"
  @amber "\e[38;2;248;196;70m"
  @green "\e[38;2;110;224;156m"
  @cyan "\e[38;2;111;214;214m"
  @magenta "\e[38;2;214;155;255m"
  @white "\e[38;2;244;242;238m"

  @spark_chars {"_", ".", "-", ":", "=", "+", "*", "#"}

  @doc """
  Starts EMLX on demand and configures Nx defaults for the active device.
  """
  def ensure_emlx! do
    case :persistent_term.get({__MODULE__, :emlx_device}, :unset) do
      :unset ->
        {:ok, _} = Application.ensure_all_started(:emlx)
        dev = EMLX.default_device()
        Nx.global_default_backend({EMLX.Backend, device: dev})
        Nx.Defn.global_default_options(compiler: EMLX)
        :persistent_term.put({__MODULE__, :emlx_device}, dev)
        dev

      dev ->
        dev
    end
  end

  @doc """
  Prints a compact welcome banner and quick-start commands.
  """
  def help do
    IO.puts("""
    #{@amber}#{@bold}PlayDemo#{@reset} #{@dim}| Elixir #{System.version()} / OTP #{:erlang.system_info(:otp_release)} / Nx + EMLX#{@reset}
      #{@cyan}PlayDemo.gpt("To be, or ")#{@reset}  #{@dim}MicroGPT 2-layer Transformer inference#{@reset}
      #{@cyan}PlayDemo.train_spiral()#{@reset}     #{@dim}Nx.Defn.grad MLP training + boundary map#{@reset}
      #{@cyan}PlayDemo.julia()#{@reset}            #{@dim}EMLX GPU Julia set in true-color ANSI#{@reset}
      #{@cyan}PlayDemo.svd()#{@reset}              #{@dim}Accelerate.framework SVD + GPU matmul#{@reset}
      #{@cyan}PlayDemo.device()#{@reset}           #{@dim}EMLX.device_info(:gpu) hardware & limits#{@reset}
    """)

    :ok
  end

  @doc """
  Queries `EMLX.device_info(:gpu)`, prints a formatted hardware summary,
  and returns the raw device info map.
  """
  def device do
    dev = ensure_emlx!()
    info = EMLX.device_info(:gpu)

    name = Map.get(info, "device_name", "n/a")
    arch = Map.get(info, "architecture", "n/a")
    mem = format_bytes(Map.get(info, "memory_size"))
    workset = format_bytes(Map.get(info, "max_recommended_working_set_size"))
    max_buf = format_bytes(Map.get(info, "max_buffer_length"))

    IO.puts(
      "#{@amber}#{@bold}[EMLX Device Info]#{@reset} #{@dim}EMLX.device_info(:gpu) | default :#{dev}#{@reset}"
    )

    IO.puts("  #{@cyan}Device name     #{@reset}  #{@white}#{name}#{@reset}")
    IO.puts("  #{@cyan}Architecture    #{@reset}  #{@green}#{arch}#{@reset}")
    IO.puts("  #{@cyan}Memory size     #{@reset}  #{@white}#{mem}#{@reset}")
    IO.puts("  #{@cyan}Max working set #{@reset}  #{@white}#{workset}#{@reset}")
    IO.puts("  #{@cyan}Max buffer len  #{@reset}  #{@white}#{max_buf}#{@reset}")

    if is_integer(info["resource_limit"]) do
      IO.puts("  #{@cyan}Resource limit  #{@reset}  #{@dim}#{info["resource_limit"]}#{@reset}")
    end

    info
  end

  defp format_bytes(bytes) when is_integer(bytes) and bytes >= 1_073_741_824 do
    "#{Float.round(bytes / 1_073_741_824, 2)} GiB (#{bytes} B)"
  end

  defp format_bytes(bytes) when is_integer(bytes) and bytes >= 1_048_576 do
    "#{Float.round(bytes / 1_048_576, 1)} MiB (#{bytes} B)"
  end

  defp format_bytes(bytes) when is_integer(bytes) and bytes >= 1024 do
    "#{Float.round(bytes / 1024, 1)} KiB (#{bytes} B)"
  end

  defp format_bytes(bytes) when is_integer(bytes) and bytes >= 0 do
    "#{bytes} B"
  end

  defp format_bytes(_), do: "n/a"

  # =========================================================================
  # Demo 1: MicroGPT (char-level 2-layer Transformer on EMLX)
  # =========================================================================

  @doc """
  Runs a 2-layer, 4-head, 64-dim character-level Transformer using EMLX
  and streams generated Shakespeare tokens directly to the terminal.
  """
  def gpt(prompt \\ "To be, or ", opts \\ []) do
    dev = ensure_emlx!()
    max_tokens = Keyword.get(opts, :tokens, 74)
    {params, c2i, i2c, meta} = load_microgpt!()
    mask = causal_mask(@block_size)

    IO.puts(
      "#{@amber}#{@bold}[MicroGPT]#{@reset} #{@dim}#{meta.params} params | #{meta.n_layer}L #{meta.n_head}H #{meta.n_embd}d | EMLX :#{dev}#{@reset}"
    )

    IO.write("#{@amber}#{prompt}#{@reset}")

    space_id = Map.get(c2i, ?\s, 0)

    init_ids =
      prompt
      |> String.to_charlist()
      |> Enum.map(&Map.get(c2i, &1, space_id))

    init_ids = if init_ids == [], do: [space_id], else: init_ids

    t0 = System.monotonic_time(:millisecond)

    final_ids =
      Enum.reduce(1..max_tokens, init_ids, fn _, acc ->
        ctx = Enum.take(acc, -@block_size)
        pos = length(ctx) - 1
        padded = ctx ++ List.duplicate(0, @block_size - length(ctx))
        x = Nx.tensor([padded], type: :s32)
        next_id = gpt_next_token(params, x, mask, Nx.tensor(pos, type: :s32)) |> Nx.to_number()
        ch = Map.fetch!(i2c, next_id)
        IO.write("#{@green}#{<<ch::utf8>>}#{@reset}")
        acc ++ [next_id]
      end)

    elapsed_ms = max(1, System.monotonic_time(:millisecond) - t0)
    tok_s = Float.round(max_tokens * 1000.0 / elapsed_ms, 1)

    IO.puts(
      "\n#{@dim}generated #{max_tokens} tokens in #{elapsed_ms} ms (#{tok_s} tok/s) on EMLX :#{dev}#{@reset}"
    )

    final_ids |> Enum.map(&Map.fetch!(i2c, &1)) |> List.to_string()
  end

  defn rms_norm(x, g) do
    ms = Nx.mean(x * x, axes: [-1], keep_axes: true)
    x * Nx.rsqrt(ms + 1.0e-5) * g
  end

  defn gpt_block(x, layer, mask) do
    {b, t, c} = Nx.shape(x)
    h = rms_norm(x, layer.g1)
    qkv = Nx.dot(h, [2], layer.wqkv, [0])
    q = Nx.slice_along_axis(qkv, 0, c, axis: 2)
    k = Nx.slice_along_axis(qkv, c, c, axis: 2)
    v = Nx.slice_along_axis(qkv, c * 2, c, axis: 2)

    q = q |> Nx.reshape({b, t, @n_head, @head_dim}) |> Nx.transpose(axes: [0, 2, 1, 3])
    k = k |> Nx.reshape({b, t, @n_head, @head_dim}) |> Nx.transpose(axes: [0, 2, 1, 3])
    v = v |> Nx.reshape({b, t, @n_head, @head_dim}) |> Nx.transpose(axes: [0, 2, 1, 3])

    att = Nx.dot(q, [3], [0, 1], k, [3], [0, 1]) * @inv_sqrt_head_dim + mask
    att_max = Nx.reduce_max(att, axes: [-1], keep_axes: true)
    att_exp = Nx.exp(att - att_max)
    att_w = att_exp / Nx.sum(att_exp, axes: [-1], keep_axes: true)

    y = Nx.dot(att_w, [3], [0, 1], v, [2], [0, 1])
    y = y |> Nx.transpose(axes: [0, 2, 1, 3]) |> Nx.reshape({b, t, c})
    x = x + Nx.dot(y, [2], layer.wo, [0])

    h2 = rms_norm(x, layer.g2)
    m = Nx.dot(h2, [2], layer.w1, [0])
    m = 0.5 * m * (1.0 + Nx.tanh(0.7978845608 * (m + 0.044715 * m * m * m)))
    x + Nx.dot(m, [2], layer.w2, [0])
  end

  defn gpt_next_token(params, idx, mask, pos) do
    {vocab_size, _} = Nx.shape(params.wte)
    one_hot_tok = Nx.equal(Nx.new_axis(idx, -1), Nx.iota({vocab_size})) |> Nx.as_type(:f32)
    tok = Nx.dot(one_hot_tok, [2], params.wte, [0])
    x = tok + params.wpe
    x = gpt_block(x, params.l0, mask)
    x = gpt_block(x, params.l1, mask)
    x = rms_norm(x, params.gf)
    pos_mask = Nx.equal(Nx.iota({@block_size}), pos) |> Nx.as_type(:f32)
    h_last = Nx.dot(pos_mask, Nx.squeeze(x, axes: [0]))
    logits = Nx.dot(h_last, params.wte |> Nx.transpose())
    Nx.argmax(logits)
  end

  defp causal_mask(t) do
    rows = Nx.iota({t, 1})
    cols = Nx.iota({1, t})
    Nx.select(Nx.greater(cols, rows), -1.0e9, 0.0) |> Nx.reshape({1, 1, t, t})
  end

  defp microgpt_weights_path do
    candidates = [
      Path.join([:code.priv_dir(:play_demo) |> to_string(), "microgpt.bin"]),
      "/usr/local/emlx/deps/play_demo/priv/microgpt.bin",
      "/tmp/emlx-wasm-build/play_demo_src/microgpt.bin"
    ]

    Enum.find(candidates, fn p -> is_binary(p) and File.exists?(p) end) ||
      raise "microgpt.bin weights file not found"
  end

  defp load_microgpt! do
    case :persistent_term.get({__MODULE__, :microgpt_model}, :unset) do
      :unset ->
        bin = File.read!(microgpt_weights_path())

        <<"MGPT", 1::unsigned-little-16, vocab_size::unsigned-little-16,
          n_embd::unsigned-little-16, n_head::unsigned-little-16,
          n_layer::unsigned-little-16, block_size::unsigned-little-16,
          vocab_bin::binary-size(vocab_size), rest::binary>> = bin

        chars = :erlang.binary_to_list(vocab_bin)
        c2i = chars |> Enum.with_index() |> Map.new()
        i2c = chars |> Enum.with_index() |> Map.new(fn {c, i} -> {i, c} end)

        {wte, rest} = take_f16_tensor(rest, {vocab_size, n_embd})
        {wpe, rest} = take_f16_tensor(rest, {block_size, n_embd})
        {l0, rest} = take_layer(rest, n_embd)
        {l1, rest} = take_layer(rest, n_embd)
        {gf, <<>>} = take_f16_tensor(rest, {n_embd})

        params = %{wte: wte, wpe: wpe, l0: l0, l1: l1, gf: gf}

        param_count =
          vocab_size * n_embd + block_size * n_embd +
            2 * (n_embd + n_embd * n_embd * 3 + n_embd * n_embd + n_embd + n_embd * n_embd * 4) +
            n_embd

        meta = %{
          vocab_size: vocab_size,
          n_embd: n_embd,
          n_head: n_head,
          n_layer: n_layer,
          block_size: block_size,
          params: param_count
        }

        model = {params, c2i, i2c, meta}
        :persistent_term.put({__MODULE__, :microgpt_model}, model)
        model

      model ->
        model
    end
  end

  defp take_layer(rest, c) do
    {g1, rest} = take_f16_tensor(rest, {c})
    {wqkv, rest} = take_f16_tensor(rest, {c, c * 3})
    {wo, rest} = take_f16_tensor(rest, {c, c})
    {g2, rest} = take_f16_tensor(rest, {c})
    {w1, rest} = take_f16_tensor(rest, {c, c * 2})
    {w2, rest} = take_f16_tensor(rest, {c * 2, c})
    {%{g1: g1, wqkv: wqkv, wo: wo, g2: g2, w1: w1, w2: w2}, rest}
  end

  defp take_f16_tensor(rest, shape) do
    elems = Tuple.product(shape)
    byte_len = elems * 2
    <<chunk::binary-size(^byte_len), tail::binary>> = rest
    t = chunk |> Nx.from_binary(:f16) |> Nx.reshape(shape) |> Nx.as_type(:f32)
    {t, tail}
  end

  # =========================================================================
  # Demo 2: Real Nx.Defn.grad Autodiff Training on a 2D Spiral
  # =========================================================================

  @doc """
  Trains a 2-layer MLP (2 -> 24 -> 24 -> 2) on a two-arm 2D spiral using
  real reverse-mode autodiff (Nx.Defn.value_and_grad) compiled with EMLX,
  then renders the live loss sparkline and 2D true-color decision boundary.
  """
  def train_spiral(opts \\ []) do
    dev = ensure_emlx!()
    steps = Keyword.get(opts, :steps, 80)
    lr = Keyword.get(opts, :lr, 0.06)

    IO.puts(
      "#{@amber}#{@bold}[Autodiff Training]#{@reset} #{@dim}Nx.Defn.value_and_grad | MLP 2->24->24->2 | #{steps} Adam steps | EMLX :#{dev}#{@reset}"
    )

    {xs, ys, raw_pts} = make_spiral_data(48)
    params = init_mlp_params()
    m_state = zero_tree(params)
    v_state = zero_tree(params)

    t0 = System.monotonic_time(:millisecond)

    {params, losses, last_acc} =
      Enum.reduce(1..steps, {params, [], 0.0}, fn step, {p, hist, _acc} ->
        {loss_t, acc_t, np, nm, nv} =
          spiral_train_step(p, m_state_get(step, m_state), v_state_get(step, v_state), xs, ys, Nx.tensor(step * 1.0), Nx.tensor(lr))

        # Keep optimizer state in process dict for clean loop without extra tuple noise
        Process.put({__MODULE__, :spiral_m}, nm)
        Process.put({__MODULE__, :spiral_v}, nv)

        loss = Nx.to_number(loss_t)
        acc = Nx.to_number(acc_t) * 100.0
        hist = [loss | hist]

        if step == 1 or rem(step, 20) == 0 or step == steps do
          spark = render_sparkline(Enum.reverse(hist), 24)

          IO.puts(
            "  #{@cyan}step #{String.pad_leading(Integer.to_string(step), 3)}/#{steps}#{@reset}  " <>
              "loss=#{@amber}#{:io_lib.format("~7.4f", [loss])}#{@reset}  " <>
              "acc=#{@green}#{:io_lib.format("~5.1f", [acc])}%#{@reset}  #{@magenta}#{spark}#{@reset}"
          )
        end

        {np, hist, acc}
      end)

    Process.delete({__MODULE__, :spiral_m})
    Process.delete({__MODULE__, :spiral_v})

    elapsed_ms = max(1, System.monotonic_time(:millisecond) - t0)

    # Evaluate decision boundary over a 48x16 grid on EMLX GPU
    w = 48
    h = 16
    probs = eval_spiral_grid(params, w: w, h: h) |> Nx.to_flat_list()
    render_spiral_boundary(probs, w, h, raw_pts)

    IO.puts(
      "#{@dim}trained #{steps} steps in #{elapsed_ms} ms | final accuracy #{Float.round(last_acc, 1)}% | EMLX :#{dev}#{@reset}"
    )

    %{steps: steps, final_loss: hd(losses), accuracy: Float.round(last_acc, 1), ms: elapsed_ms}
  end

  defp m_state_get(1, init), do: init
  defp m_state_get(_, _), do: Process.get({__MODULE__, :spiral_m})

  defp v_state_get(1, init), do: init
  defp v_state_get(_, _), do: Process.get({__MODULE__, :spiral_v})

  defp make_spiral_data(n_per_class) do
    pts0 =
      for i <- 0..(n_per_class - 1) do
        r = (i + 1) / n_per_class
        theta = r * 3.8
        {r * :math.cos(theta), r * :math.sin(theta), 0}
      end

    pts1 =
      for i <- 0..(n_per_class - 1) do
        r = (i + 1) / n_per_class
        theta = r * 3.8 + :math.pi()
        {r * :math.cos(theta), r * :math.sin(theta), 1}
      end

    pts = pts0 ++ pts1
    xs = Enum.map(pts, fn {x, y, _} -> [x, y] end) |> Nx.tensor(type: :f32)
    ys = Enum.map(pts, fn {_, _, c} -> c end) |> Nx.tensor(type: :s32)
    {xs, ys, pts}
  end

  defp init_mlp_params do
    key = Nx.Random.key(7)
    {w1, key} = Nx.Random.normal(key, 0.0, 0.7, shape: {2, 24}, type: :f32)
    {w2, key} = Nx.Random.normal(key, 0.0, 0.35, shape: {24, 24}, type: :f32)
    {w3, _key} = Nx.Random.normal(key, 0.0, 0.35, shape: {24, 2}, type: :f32)

    %{
      w1: w1,
      b1: Nx.broadcast(0.0, {24}),
      w2: w2,
      b2: Nx.broadcast(0.0, {24}),
      w3: w3,
      b3: Nx.broadcast(0.0, {2})
    }
  end

  defp zero_tree(map) do
    Map.new(map, fn {k, v} -> {k, Nx.broadcast(0.0, Nx.shape(v))} end)
  end

  defn mlp_logits(p, x) do
    h1 = Nx.tanh(Nx.dot(x, p.w1) + p.b1)
    h2 = Nx.tanh(Nx.dot(h1, p.w2) + p.b2)
    Nx.dot(h2, p.w3) + p.b3
  end

  defn spiral_loss(p, x, y) do
    logits = mlp_logits(p, x)
    m = Nx.reduce_max(logits, axes: [-1], keep_axes: true)
    shifted = logits - m
    log_probs = shifted - Nx.log(Nx.sum(Nx.exp(shifted), axes: [-1], keep_axes: true))
    one_hot = Nx.equal(Nx.iota({2}), Nx.new_axis(y, 1))
    -Nx.mean(Nx.sum(log_probs * one_hot, axes: [-1]))
  end

  defn spiral_train_step(p, m_st, v_st, x, y, step, lr) do
    {loss, grads} = value_and_grad(p, fn params -> spiral_loss(params, x, y) end)
    logits = mlp_logits(p, x)
    preds = Nx.argmax(logits, axis: -1)
    acc = Nx.mean(Nx.equal(preds, y))

    b1 = 0.9
    b2 = 0.99
    eps = 1.0e-8
    bc1 = 1.0 - Nx.pow(b1, step)
    bc2 = 1.0 - Nx.pow(b2, step)

    {np, nm, nv} = adam_update_map(p, m_st, v_st, grads, b1, b2, eps, bc1, bc2, lr)
    {loss, acc, np, nm, nv}
  end

  deftransformp adam_update_map(p, m, v, g, b1, b2, eps, bc1, bc2, lr) do
    Enum.reduce(Map.keys(p), {%{}, %{}, %{}}, fn k, {ap, am, av} ->
      nm = Nx.add(Nx.multiply(b1, m[k]), Nx.multiply(Nx.subtract(1.0, b1), g[k]))
      nv = Nx.add(Nx.multiply(b2, v[k]), Nx.multiply(Nx.subtract(1.0, b2), Nx.multiply(g[k], g[k])))
      m_hat = Nx.divide(nm, bc1)
      v_hat = Nx.divide(nv, bc2)
      np = Nx.subtract(p[k], Nx.divide(Nx.multiply(lr, m_hat), Nx.add(Nx.sqrt(v_hat), eps)))
      {Map.put(ap, k, np), Map.put(am, k, nm), Map.put(av, k, nv)}
    end)
  end

  defn eval_spiral_grid(p, opts \\ []) do
    w = opts[:w]
    h = opts[:h]
    xs = Nx.linspace(-1.15, 1.15, n: w)
    ys = Nx.linspace(1.15, -1.15, n: h)
    gx = Nx.broadcast(xs, {h, w}) |> Nx.reshape({h * w, 1})
    gy = Nx.broadcast(Nx.new_axis(ys, 1), {h, w}) |> Nx.reshape({h * w, 1})
    grid = Nx.concatenate([gx, gy], axis: 1)
    logits = mlp_logits(p, grid)
    m = Nx.reduce_max(logits, axes: [-1], keep_axes: true)
    exps = Nx.exp(logits - m)
    probs = exps / Nx.sum(exps, axes: [-1], keep_axes: true)
    Nx.dot(probs, Nx.tensor([0.0, 1.0], type: :f32)) |> Nx.reshape({h, w})
  end

  defp render_spiral_boundary(probs, w, h, pts) do
    # Render 24-bit true-color ANSI heatmap using 7-bit-safe background cells
    # so XNU serial console output renders cleanly without UTF-8 parity stripping.
    pt_map =
      Enum.reduce(pts, %{}, fn {x, y, c}, acc ->
        col = round((x + 1.15) / 2.30 * (w - 1)) |> max(0) |> min(w - 1)
        row = round((1.15 - y) / 2.30 * (h - 1)) |> max(0) |> min(h - 1)
        Map.put(acc, {row, col}, c)
      end)

    prob_tuple = List.to_tuple(probs)

    lines =
      for r <- 0..(h - 1) do
        cells =
          for c <- 0..(w - 1) do
            p = elem(prob_tuple, r * w + c)
            {br, bg, bb} = boundary_rgb(p)

            case Map.get(pt_map, {r, c}) do
              0 -> "\e[48;2;#{br};#{bg};#{bb}m\e[38;2;255;214;110m+"
              1 -> "\e[48;2;#{br};#{bg};#{bb}m\e[38;2;150;235;255mo"
              nil -> "\e[48;2;#{br};#{bg};#{bb}m "
            end
          end

        ["  ", cells, @reset]
      end

    IO.puts(Enum.intersperse(lines, "\n"))
  end

  defp boundary_rgb(p) do
    # Warm amber/terracotta for class 0 -> deep slate boundary -> teal/indigo for class 1
    p = max(0.0, min(1.0, p))
    r = round(140 * (1.0 - p) + 22 * p)
    g = round(68 * (1.0 - p) + 112 * p)
    b = round(26 * (1.0 - p) + 148 * p)
    {r, g, b}
  end

  defp render_sparkline(values, max_len) do
    vals =
      if length(values) > max_len do
        stride = length(values) / max_len
        for i <- 0..(max_len - 1), do: Enum.at(values, trunc(i * stride))
      else
        values
      end

    lo = Enum.min(vals)
    hi = Enum.max(vals)
    span = max(hi - lo, 1.0e-6)

    vals
    |> Enum.map(fn v ->
      idx = trunc((v - lo) / span * 7.0) |> max(0) |> min(7)
      elem(@spark_chars, idx)
    end)
    |> Enum.join()
  end

  # =========================================================================
  # Demo 3: True-Color ANSI Julia Set Fractal on EMLX GPU
  # =========================================================================

  @doc """
  Computes a Julia set fractal (z <- z^2 + c) as vectorized Nx tensors on
  EMLX GPU and renders it in 24-bit true-color ANSI half-blocks.
  """
  def julia(opts) when is_list(opts) do
    julia(-0.745, 0.186, opts)
  end

  def julia(cx \\ -0.745, cy \\ 0.186, opts \\ []) do
    dev = ensure_emlx!()
    w = Keyword.get(opts, :width, 72)
    h = Keyword.get(opts, :height, 24)
    iters = Keyword.get(opts, :iters, 24)

    IO.puts(
      "#{@amber}#{@bold}[Nx GPU Fractal]#{@reset} #{@dim}Julia set c=#{cx}+#{cy}i | #{w}x#{h} x #{iters} iters | EMLX :#{dev}#{@reset}"
    )

    t0 = System.monotonic_time(:millisecond)
    grid = julia_kernel(Nx.tensor(cx, type: :f32), Nx.tensor(cy, type: :f32), w: w, h: h, iters: iters)
    vals = grid |> Nx.to_flat_list() |> List.to_tuple()
    elapsed_ms = max(1, System.monotonic_time(:millisecond) - t0)

    lines =
      for r <- 0..(h - 1) do
        cells =
          for c <- 0..(w - 1) do
            {br, bg, bb} = fractal_palette(elem(vals, r * w + c), iters)
            "\e[48;2;#{br};#{bg};#{bb}m "
          end

        ["  ", cells, @reset]
      end

    IO.puts(Enum.intersperse(lines, "\n"))

    IO.puts(
      "#{@dim}computed #{w * h} pixels (#{iters} iterations) in #{elapsed_ms} ms on EMLX :#{dev}#{@reset}"
    )

    %{width: w, height: h, iters: iters, ms: elapsed_ms}
  end

  defn julia_kernel(cx, cy, opts \\ []) do
    w = opts[:w]
    h = opts[:h]
    iters = opts[:iters]
    xs = Nx.linspace(-1.65, 1.65, n: w)
    ys = Nx.linspace(1.05, -1.05, n: h)
    zr = Nx.broadcast(xs, {h, w})
    zi = Nx.broadcast(Nx.new_axis(ys, 1), {h, w})
    acc = Nx.broadcast(0.0, {h, w})

    {_zr, _zi, count, _cx, _cy} =
      while {zr, zi, acc, cx, cy}, _i <- 1..iters do
        zr2 = zr * zr
        zi2 = zi * zi
        mag2 = zr2 + zi2
        inside = Nx.less_equal(mag2, 4.0)
        nzr = Nx.select(inside, zr2 - zi2 + cx, zr)
        nzi = Nx.select(inside, 2.0 * zr * zi + cy, zi)
        nacc = acc + Nx.select(inside, 1.0, 0.0)
        {nzr, nzi, nacc, cx, cy}
      end

    count
  end

  defp fractal_palette(count, iters) do
    if count >= iters - 0.5 do
      {7, 8, 13}
    else
      t = count / iters
      # Cosine gold-violet-cyan palette tuned for dark terminals
      r = round(128 + 127 * :math.cos(6.28318 * (t + 0.08))) |> max(0) |> min(255)
      g = round(115 + 115 * :math.cos(6.28318 * (t + 0.24))) |> max(0) |> min(255)
      b = round(132 + 120 * :math.cos(6.28318 * (t + 0.52))) |> max(0) |> min(255)
      {r, g, b}
    end
  end

  # =========================================================================
  # Demo 4: Zero-GPL Accelerate.framework SVD + EMLX GPU Matmul Check
  # =========================================================================

  @doc """
  Exercises zero-GPL Accelerate.framework (OpenBLAS + CLAPACK) via
  Nx.LinAlg.svd/1 and runs an EMLX GPU matrix multiplication timing check.
  """
  def svd(n \\ 32) do
    dev = ensure_emlx!()

    IO.puts(
      "#{@amber}#{@bold}[Accelerate SVD + GPU Matmul]#{@reset} #{@dim}zero-GPL OpenBLAS + CLAPACK | EMLX :#{dev}#{@reset}"
    )

    # Construct a deterministic full-rank n x n matrix with structured spectrum
    key = Nx.Random.key(2026)
    {q_raw, key} = Nx.Random.normal(key, 0.0, 1.0, shape: {n, n}, type: :f32)
    {r_raw, _key} = Nx.Random.normal(key, 0.0, 1.0, shape: {n, n}, type: :f32)
    weights = Nx.exp(Nx.linspace(0.0, -3.0, n: n))
    a = Nx.divide(Nx.dot(Nx.multiply(q_raw, weights), r_raw), :math.sqrt(n))

    t_svd0 = System.monotonic_time(:millisecond)
    {u, s, vt} = Nx.LinAlg.svd(a)
    s_list = Nx.to_flat_list(s)
    svd_ms = max(1, System.monotonic_time(:millisecond) - t_svd0)

    recon = Nx.dot(Nx.multiply(u, s), vt)
    diff = Nx.subtract(recon, a)
    num = Nx.sqrt(Nx.sum(Nx.multiply(diff, diff)))
    den = Nx.sqrt(Nx.sum(Nx.multiply(a, a)))
    rel_err = Nx.to_number(Nx.divide(num, den))

    eye = Nx.equal(Nx.iota({n, 1}), Nx.iota({1, n})) |> Nx.as_type(:f32)
    utu = Nx.dot(Nx.transpose(u), u)
    orth_err = Nx.to_number(Nx.sqrt(Nx.sum(Nx.pow(Nx.subtract(utu, eye), 2))))

    IO.puts(
      "  #{@cyan}SVD #{n}x#{n}#{@reset}  time=#{@amber}#{svd_ms} ms#{@reset}  " <>
        "recon_err=#{@green}#{:io_lib.format("~.2e", [rel_err])}#{@reset}  " <>
        "orth_err=#{@green}#{:io_lib.format("~.2e", [orth_err])}#{@reset}"
    )

    top_s = Enum.take(s_list, 8)
    s_max = max(hd(top_s), 1.0e-6)
    IO.puts("  #{@dim}Top singular values:#{@reset}")

    top_s
    |> Enum.with_index(1)
    |> Enum.each(fn {sv, idx} ->
      bar_len = round(sv / s_max * 28) |> max(1)
      bar = String.duplicate(" ", bar_len)
      IO.puts(
        "    #{@dim}s#{idx}#{@reset} #{@white}#{:io_lib.format("~7.3f", [sv])}#{@reset}  \e[48;2;248;196;70m#{bar}#{@reset}"
      )
    end)

    # EMLX GPU matmul timing check (256 x 256 f32)
    m = 256
    k2 = Nx.Random.key(99)
    {ma, k2} = Nx.Random.normal(k2, 0.0, 1.0, shape: {m, m}, type: :f32)
    {mb, _} = Nx.Random.normal(k2, 0.0, 1.0, shape: {m, m}, type: :f32)
    # Warmup single op before timing
    _ = Nx.dot(ma, mb) |> Nx.sum() |> Nx.to_number()

    t_mm0 = System.monotonic_time(:microsecond)
    mc = Nx.dot(ma, mb)
    chk = mc |> Nx.sum() |> Nx.to_number()
    mm_us = max(1, System.monotonic_time(:microsecond) - t_mm0)
    mm_ms = Float.round(mm_us / 1000.0, 2)
    flops = 2.0 * m * m * m
    gflops = Float.round(flops / (mm_us * 1000.0), 2)

    IO.puts(
      "  #{@cyan}Matmul #{m}x#{m}#{@reset}  time=#{@amber}#{mm_ms} ms#{@reset}  " <>
        "throughput=#{@green}#{gflops} GFLOP/s#{@reset}  " <>
        "checksum=#{@dim}#{Float.round(chk, 2)}#{@reset}"
    )

    %{
      svd_n: n,
      svd_ms: svd_ms,
      recon_err: rel_err,
      orth_err: orth_err,
      matmul_ms: mm_ms,
      gflops: gflops
    }
  end
end
