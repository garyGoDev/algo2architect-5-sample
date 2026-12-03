# Source loading and provenance helpers for the qualitative POMDP teaching model.

using JSON3
using CSV
using DataFrames

function _resolve_evidence_source_path(repo_root::AbstractString, source_path::AbstractString)
    return isabspath(source_path) ? String(source_path) : abspath(joinpath(repo_root, source_path))
end

function load_evidence_source_manifest(manifest_path::AbstractString)
    absolute_path = abspath(manifest_path)
    isfile(absolute_path) || throw(ArgumentError("Evidence source manifest not found: $absolute_path"))
    return JSON3.read(read(absolute_path, String))
end

function known_evidence_source_refs(manifest)
    refs = Set{String}()
    sources = getproperty(manifest, :sources)
    for source in sources
        haskey(source, :source_refs) || continue
        for source_ref in source.source_refs
            push!(refs, String(source_ref))
        end
    end
    return refs
end

function load_json_evidence_source(source_path::AbstractString; preview_records::Int=20)
    absolute_path = abspath(source_path)
    isfile(absolute_path) || throw(ArgumentError("JSON evidence source not found: $absolute_path"))
    preview_records >= 0 || throw(ArgumentError("preview_records must be non-negative"))
    json = JSON3.read(read(absolute_path, String))
    record_count = haskey(json, :records) ? length(json.records) : nothing
    preview = if haskey(json, :records) && preview_records > 0
        preview_count = min(record_count, preview_records)
        json.records[1:preview_count]
    else
        nothing
    end
    return (; source_path=absolute_path, record_count, preview, content=json)
end

function load_csv_evidence_source(source_path::AbstractString; preview_rows::Int=20)
    absolute_path = abspath(source_path)
    isfile(absolute_path) || throw(ArgumentError("CSV evidence source not found: $absolute_path"))
    preview_rows >= 0 || throw(ArgumentError("preview_rows must be non-negative"))
    frame = CSV.read(absolute_path, DataFrame)
    preview_count = min(nrow(frame), preview_rows)
    column_names = names(frame)
    preview = [
        Dict(
            String(column_name) => frame[row_index, column_name]
            for column_name in column_names
        )
        for row_index in 1:preview_count
    ]
    return (; source_path=absolute_path, record_count=nrow(frame), preview)
end

function load_text_evidence_source(source_path::AbstractString; preview_lines::Int=40)
    absolute_path = abspath(source_path)
    isfile(absolute_path) || throw(ArgumentError("Text evidence source not found: $absolute_path"))
    preview_lines >= 0 || throw(ArgumentError("preview_lines must be non-negative"))
    lines = readlines(absolute_path)
    preview_count = min(length(lines), preview_lines)
    preview = preview_count == 0 ? "" : join(lines[1:preview_count], "\n")
    return (; source_path=absolute_path, line_count=length(lines), preview)
end

"""
    load_evidence_source_snapshot(manifest_path; repo_root=pwd(), preview_rows=20, preview_lines=40)

Loads the source registry and a bounded preview of every source. It is a read-only
source inventory; it does not extract candidates or update beliefs.
"""
function load_evidence_source_snapshot(
    manifest_path::AbstractString;
    repo_root::AbstractString=pwd(),
    preview_rows::Int=20,
    preview_lines::Int=40,
)
    absolute_manifest_path = _resolve_evidence_source_path(repo_root, manifest_path)
    manifest = load_evidence_source_manifest(absolute_manifest_path)
    loaded_sources = NamedTuple[]

    for source in manifest.sources
        source_id = String(getproperty(source, :source_id))
        system = String(getproperty(source, :system))
        format = lowercase(String(getproperty(source, :format)))
        relative_path = String(getproperty(source, :path))
        absolute_source_path = _resolve_evidence_source_path(repo_root, relative_path)

        payload = if format == "json"
            full_payload = load_json_evidence_source(
                absolute_source_path;
                preview_records=preview_rows,
            )
            (source_path=full_payload.source_path,
             record_count=full_payload.record_count,
             preview=full_payload.preview)
        elseif format == "csv"
            load_csv_evidence_source(absolute_source_path; preview_rows=preview_rows)
        elseif format in ("text", "markdown")
            load_text_evidence_source(absolute_source_path; preview_lines=preview_lines)
        else
            throw(ArgumentError("Unsupported evidence source format \"$format\" for $source_id"))
        end

        push!(loaded_sources, (
            source_id=source_id,
            system=system,
            format=format,
            path=relative_path,
            authorization=String(getproperty(source, :authorization)),
            freshness_window_days=haskey(source, :freshness_window_days) ?
                source.freshness_window_days : nothing,
            source_refs=haskey(source, :source_refs) ?
                String.(source.source_refs) : String[],
            payload=payload,
        ))
    end

    return (; manifest, known_source_refs=known_evidence_source_refs(manifest), sources=loaded_sources)
end
