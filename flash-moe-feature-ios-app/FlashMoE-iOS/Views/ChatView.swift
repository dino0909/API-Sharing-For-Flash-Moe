/*
 * ChatView.swift — API Server status dashboard
 *
 * UI is now a read-only status panel showing:
 *   - HTTP API connection info (base URL, model id, key)
 *   - Live model info (layers, experts, disk usage)
 *   - Live inference stats (tokens generated, tok/s)
 *   - Model load / unload controls
 *
 * The chat input field has been removed — this device acts as a pure
 * inference server for LAN clients.
 */

import SwiftUI

struct ChatView: View {
    @Environment(FlashMoEEngine.self) private var engine

    var body: some View {
        VStack(spacing: 0) {
            HeaderBanner(engine: engine)
            ScrollView {
                LazyVStack(spacing: 16) {
                    APICard(engine: engine)
                    if let info = engine.modelInfo {
                        ModelInfoCard(info: info)
                    }
                    StatsCard(engine: engine)
                    ModelManagementCard(engine: engine)
                }
                .padding()
            }
        }
    }
}

// MARK: - Header Banner

struct HeaderBanner: View {
    let engine: FlashMoEEngine

    private var statusText: String {
        switch engine.state {
        case .idle: "等待加载模型"
        case .loading: "加载中…"
        case .ready: "就绪"
        case .generating: "推理中"
        case .error: "错误"
        }
    }

    private var statusColor: Color {
        switch engine.state {
        case .ready, .generating: .green
        case .loading: .orange
        case .error: .red
        case .idle: .gray
        }
    }

    var body: some View {
        HStack(spacing: 10) {
            Circle()
                .fill(statusColor)
                .frame(width: 10, height: 10)
            Text("Flash-MoE 推理服务")
                .font(.callout.weight(.semibold))
            Spacer()
            Text(statusText)
                .font(.caption.monospaced())
                .foregroundStyle(statusColor)
        }
        .padding(.horizontal, 16)
        .frame(height: 44)
        .frame(maxWidth: .infinity)
        .background(.ultraThinMaterial)
    }
}

// MARK: - API Card

struct APICard: View {
    let engine: FlashMoEEngine

    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            HStack {
                Image(systemName: "server.rack")
                Text("局域网连接")
                    .font(.headline)
                Spacer()
            }

            if let url = APIServer.shared.boundURL {
                InfoRow(label: "Base URL", value: "\(url)/v1", mono: true)
                InfoRow(label: "模型 ID", value: "123456", mono: true)
                InfoRow(label: "API Key", value: "123456", mono: true)
            } else {
                Text("HTTP 服务未启动")
                    .font(.callout)
                    .foregroundStyle(.secondary)
            }

            Divider()

            Text("POST /v1/chat/completions")
                .font(.footnote.monospaced())
                .foregroundStyle(.secondary)
        }
        .padding(16)
        .background(Color(.secondarySystemGroupedBackground))
        .clipShape(RoundedRectangle(cornerRadius: 14))
    }
}

// MARK: - Model Info Card

struct ModelInfoCard: View {
    let info: ModelInfo

    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            HStack {
                Image(systemName: "cpu.fill")
                Text("模型信息")
                    .font(.headline)
                Spacer()
            }
            InfoRow(label: "层数", value: "\(info.numLayers)")
            InfoRow(label: "专家数", value: "\(info.numExperts) (K=\(info.activeExpertsK))")
            InfoRow(label: "隐藏维度", value: "\(info.hiddenDim)")
            InfoRow(label: "词汇表大小", value: "\(info.vocabSize)")
            Divider()
            InfoRow(label: "权重文件", value: String(format: "%.1f MB", info.weightFileMB))
            InfoRow(label: "磁盘总大小", value: String(format: "%.2f GB", info.totalSizeMB / 1024))
        }
        .padding(16)
        .background(Color(.secondarySystemGroupedBackground))
        .clipShape(RoundedRectangle(cornerRadius: 14))
    }
}

// MARK: - Live Stats Card

struct StatsCard: View {
    let engine: FlashMoEEngine

    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            HStack {
                Image(systemName: "gauge.with.dots.needle.50percent")
                Text("实时统计")
                    .font(.headline)
                Spacer()
                if case .generating = engine.state {
                    ProgressView().scaleEffect(0.7)
                }
            }
            HStack(spacing: 8) {
                StatBox(title: "tok/s", value: String(format: "%.1f", engine.tokensPerSecond))
                StatBox(title: "已生成", value: "\(engine.tokensGenerated)")
                StatBox(title: "首 token", value: String(format: "%.0f ms", engine.timeToFirstToken))
            }
            Divider()
            InfoRow(label: "累计请求数", value: "\(engine.apiRequestsServed)", mono: true)
            InfoRow(label: "累计 tokens", value: "\(engine.totalTokensServed)", mono: true)
        }
        .padding(16)
        .background(Color(.secondarySystemGroupedBackground))
        .clipShape(RoundedRectangle(cornerRadius: 14))
    }
}

struct StatBox: View {
    let title: String
    let value: String

    var body: some View {
        VStack(spacing: 4) {
            Text(value)
                .font(.system(.body, design: .rounded).weight(.semibold))
            Text(title)
                .font(.caption)
                .foregroundStyle(.secondary)
        }
        .frame(maxWidth: .infinity)
        .padding(.vertical, 10)
        .background(Color(.systemGroupedBackground))
        .clipShape(RoundedRectangle(cornerRadius: 10))
    }
}

// MARK: - Model Management Card

struct ModelManagementCard: View {
    let engine: FlashMoEEngine

    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            HStack {
                Image(systemName: "externaldrive.badge.plus")
                Text("模型管理")
                    .font(.headline)
                Spacer()
            }
            if engine.modelInfo == nil {
                Text("尚未加载模型，请在" )
                    .font(.callout)
                    .foregroundStyle(.secondary)
            } else {
                Button(role: .destructive, action: { engine.unloadModel() }) {
                    Label("卸载模型", systemImage: "eject")
                        .frame(maxWidth: .infinity, minHeight: 44)
                }
                .buttonStyle(.bordered)
            }
        }
        .padding(16)
        .background(Color(.secondarySystemGroupedBackground))
        .clipShape(RoundedRectangle(cornerRadius: 14))
    }
}

// MARK: - Info Row

struct InfoRow: View {
    let label: String
    let value: String
    var mono: Bool = false

    var body: some View {
        HStack {
            Text(label)
                .font(.subheadline)
                .foregroundStyle(.secondary)
            Spacer()
            Text(value)
                .font(mono ? .subheadline.monospaced() : .subheadline)
                .textSelection(.enabled)
                .lineLimit(1)
        }
    }
}
